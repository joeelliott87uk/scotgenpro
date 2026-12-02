"""
ScotGen MMDiT v5: a native-4K image model built to be the spatial foundation
of a later video model.

Design
------
* MMDiT hybrid, following the Seedream recipe. Dual-stream blocks first (image
  and text keep separate weights and meet in joint attention), then
  single-stream blocks (one set of weights over all tokens).
* Frozen KVAE-3D latents: 64 channels at 16x, read 2 x 2 at a time, so one
  token is 32 x 32 image pixels. A 4K frame is 128 x 128 = 16,384 tokens;
  training uses crops and downscaled whole-image views.
* Three-axis rotary positions (index, row, column). The target is index 0,
  text sits on index -1. A model made with `time_axis` keeps the whole of the
  index axis from 0 upwards for the target's frames (a still picture is one
  frame, at 0) and puts reference image k out of their way at -1 - k, so the
  same weights can go on to learn video with nothing moved. Without it (the
  first ScotGen-S), reference k sits at index k.
* Text: frozen LLM hidden states (Qwen3-4B, width 2560), RMS-normalised and
  projected. The global text vector is the masked mean of those tokens, so no
  second text model (CLIP / T5) is needed.
* References: up to dozens of clean images, each a small token grid, joined to
  the image stream. Masked references are ignored. A reference keeps its own
  index and a grid that starts at zero: it says what something looks like, not
  where in the picture it goes.
* View scale: positions are in native-token units and a scale embedding tells
  the model whether it is seeing a native crop (1) or a downscaled whole image
  (2, 4, ...), so both can be trained together.
* AdaLN-Zero with shared modulation, QK-norm attention, REPA head at about
  35% depth (DINOv2 targets), rectified flow with resolution-aware shift.
* LoRA-ready names: to_q / to_k / to_v / to_out and fc1 / fc2.

Sizes are config only (configs/models/*.yaml): S is about 0.6B parameters,
L about 2B.

Run:
    python -m scotgen.model --quick                    # tiny model, seconds
    python -m scotgen.model --device cuda              # default-size checks
    python -m scotgen.model --lora-targets lora_targets.txt
"""

import argparse
import hashlib
import math
import os
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

MODEL_VERSION = "scotgen-v5"
LN_EPS = 1e-6

# Rotary index axis: target = 0 (frames 0, 1, 2, ... in a video), text = TEXT_INDEX, and reference k = k, or
# -1 - k in a model made with time_axis, so that frames and references never share a place.
TEXT_INDEX = -1

# Slots in the shared modulation tensor [batch, 6, 3, hidden].
MOD_IMAGE_1, MOD_TEXT_1, MOD_IMAGE_2, MOD_TEXT_2, MOD_SINGLE_1, MOD_SINGLE_2 = range(6)

# Timestep shift is 1.0 for a view this many pixels wide (SD3 rule, by area).
SHIFT_BASE_PIXELS = 1024


# --------------------------------------------------------------------------
# Rotary position embedding over (index, row, column)
# --------------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    def __init__(self, axes_dim, base=10000.0):
        super().__init__()
        frequencies, axis_of = [], []
        for axis, dim in enumerate(axes_dim):
            assert dim % 2 == 0, "every rotary axis needs an even size"
            frequencies.append(1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)))
            axis_of.append(torch.full((dim // 2,), axis, dtype=torch.long))
        self.register_buffer("frequencies", torch.cat(frequencies), persistent=False)
        self.register_buffer("axis_of", torch.cat(axis_of), persistent=False)

    def forward(self, positions):
        """positions [B, N, axes] -> cos, sin of shape [B, N, head_dim // 2]."""
        angles = positions.index_select(-1, self.axis_of) * self.frequencies
        return angles.cos(), angles.sin()


def apply_rotary(x, cos, sin):
    """x: [B, heads, N, D]; cos/sin: [B, N, D/2] (interleaved pairs)."""
    b, h, n, d = x.shape
    cos, sin = cos[:, None], sin[:, None]
    pairs = x.reshape(b, h, n, d // 2, 2)
    x_even, x_odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack(
        [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos],
        dim=-1,
    )
    return rotated.reshape(b, h, n, d)


# --------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------
def _sdpa(q, k, v, mask):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def chunked_attention(q, k, v, mask=None, chunk_size=0):
    """
    Query-chunked attention for small cards (chunk_size 0 = plain attention).
    When gradients are needed every chunk is checkpointed, so backward only
    ever holds ONE chunk's score matrix.
    """
    n = q.shape[2]
    if chunk_size <= 0 or n <= chunk_size:
        return _sdpa(q, k, v, mask)

    use_checkpoint = torch.is_grad_enabled() and q.requires_grad
    outputs = []
    for start in range(0, n, chunk_size):
        q_chunk = q[:, :, start:start + chunk_size]
        if use_checkpoint:
            outputs.append(checkpoint(_sdpa, q_chunk, k, v, mask, use_reentrant=False))
        else:
            outputs.append(_sdpa(q_chunk, k, v, mask))
    return torch.cat(outputs, dim=2)


class AttentionSettings:
    """Shared by every block; set through ScotGen.set_attention_chunks()."""

    train_query_chunk = 0
    inference_query_chunk = 0


def attend(q, k, v, cos, sin, mask, settings, training):
    """q may cover only the first tokens of the sequence (image-only queries)."""
    count = q.shape[2]
    q = apply_rotary(q, cos[:, :count], sin[:, :count])
    k = apply_rotary(k, cos, sin)
    chunk = settings.train_query_chunk if training else settings.inference_query_chunk
    return chunked_attention(q, k, v, mask, chunk_size=chunk)


class StreamProjection(nn.Module):
    """
    Q/K/V/out projections with QK-norm. Explicit nn.Linear layers named
    to_q / to_k / to_v / to_out so LoRA can attach by name.
    """

    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.to_q = nn.Linear(hidden_size, hidden_size)
        self.to_k = nn.Linear(hidden_size, hidden_size)
        self.to_v = nn.Linear(hidden_size, hidden_size)
        self.to_out = nn.Linear(hidden_size, hidden_size)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def _split(self, x):
        b, n, _ = x.shape
        return x.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def query(self, x):
        return self.q_norm(self._split(self.to_q(x)))

    def key_value(self, x):
        return self.k_norm(self._split(self.to_k(x))), self._split(self.to_v(x))

    def output(self, x):
        b, _, n, _ = x.shape
        return self.to_out(x.transpose(1, 2).reshape(b, n, -1))


# --------------------------------------------------------------------------
# AdaLN-Zero (shared modulation + per-layer table)
# --------------------------------------------------------------------------
def modulated_norm(tokens, shift, scale):
    # Manual non-affine LayerNorm (also safe on DirectML).
    centred = tokens - tokens.mean(dim=-1, keepdim=True)
    variance = centred.square().mean(dim=-1, keepdim=True)
    return centred * torch.rsqrt(variance + LN_EPS) * (1 + scale) + shift


class AdaLayerNorm(nn.Module):
    """
    shift / scale / gate = shared modulation + this layer's learned table.
    Both start at zero, so every block begins as an identity (AdaLN-Zero).
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(3, hidden_size))

    def forward(self, tokens, shared):
        shift, scale, gate = (shared + self.table).unbind(dim=1)
        return modulated_norm(tokens, shift[:, None], scale[:, None]), gate[:, None]


class FinalAdaLayerNorm(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size * 2))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)

    def forward(self, tokens, embedding):
        shift, scale = self.modulation(embedding).chunk(2, dim=-1)
        return modulated_norm(tokens, shift[:, None], scale[:, None])


class MLP(nn.Module):
    """Named fc1 / fc2 so LoRA can target them."""

    def __init__(self, hidden_size, mlp_ratio=4.0):
        super().__init__()
        inner = int(hidden_size * mlp_ratio)
        self.fc1 = nn.Linear(hidden_size, inner)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(inner, hidden_size)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


# --------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------
class DualStreamBlock(nn.Module):
    """MMDiT block: separate image and text weights, joint attention."""

    def __init__(self, hidden_size, num_heads, mlp_ratio, settings):
        super().__init__()
        self.settings = settings

        self.image_norm1 = AdaLayerNorm(hidden_size)
        self.text_norm1 = AdaLayerNorm(hidden_size)
        self.image_attn = StreamProjection(hidden_size, num_heads)
        self.text_attn = StreamProjection(hidden_size, num_heads)

        self.image_norm2 = AdaLayerNorm(hidden_size)
        self.text_norm2 = AdaLayerNorm(hidden_size)
        self.image_mlp = MLP(hidden_size, mlp_ratio)
        self.text_mlp = MLP(hidden_size, mlp_ratio)

    def forward(self, image_tokens, text_tokens, modulation, cos, sin, mask=None):
        length = image_tokens.shape[1]
        image_n, image_gate = self.image_norm1(image_tokens, modulation[:, MOD_IMAGE_1])
        text_n, text_gate = self.text_norm1(text_tokens, modulation[:, MOD_TEXT_1])

        image_k, image_v = self.image_attn.key_value(image_n)
        text_k, text_v = self.text_attn.key_value(text_n)
        out = attend(
            torch.cat([self.image_attn.query(image_n), self.text_attn.query(text_n)], dim=2),
            torch.cat([image_k, text_k], dim=2),
            torch.cat([image_v, text_v], dim=2),
            cos, sin, mask, self.settings, self.training,
        )

        image_tokens = image_tokens + image_gate * self.image_attn.output(out[:, :, :length])
        text_tokens = text_tokens + text_gate * self.text_attn.output(out[:, :, length:])

        image_n, image_gate = self.image_norm2(image_tokens, modulation[:, MOD_IMAGE_2])
        text_n, text_gate = self.text_norm2(text_tokens, modulation[:, MOD_TEXT_2])
        image_tokens = image_tokens + image_gate * self.image_mlp(image_n)
        text_tokens = text_tokens + text_gate * self.text_mlp(text_n)
        return image_tokens, text_tokens


class SingleStreamBlock(nn.Module):
    """One set of weights over [image tokens | text tokens]."""

    def __init__(self, hidden_size, num_heads, mlp_ratio, settings, image_only_output=False):
        super().__init__()
        self.settings = settings
        self.image_only_output = image_only_output      # last block: text is not read again

        self.norm1 = AdaLayerNorm(hidden_size)
        self.attn = StreamProjection(hidden_size, num_heads)
        self.norm2 = AdaLayerNorm(hidden_size)
        self.mlp = MLP(hidden_size, mlp_ratio)

    def forward(self, tokens, image_length, modulation, cos, sin, mask=None):
        normed, gate = self.norm1(tokens, modulation[:, MOD_SINGLE_1])
        k, v = self.attn.key_value(normed)

        if self.image_only_output:
            tokens = tokens[:, :image_length]
            normed = normed[:, :image_length]

        out = attend(self.attn.query(normed), k, v, cos, sin, mask, self.settings, self.training)
        tokens = tokens + gate * self.attn.output(out)

        normed, gate = self.norm2(tokens, modulation[:, MOD_SINGLE_2])
        return tokens + gate * self.mlp(normed)


# --------------------------------------------------------------------------
# Scalar embeddings (timestep, view scale)
# --------------------------------------------------------------------------
class ScalarEmbedding(nn.Module):
    def __init__(self, hidden_size, input_scale, frequency_dim=256):
        super().__init__()
        self.input_scale = input_scale
        half = frequency_dim // 2
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(half) / half)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.embedding = nn.Sequential(
            nn.Linear(frequency_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, value):
        angles = value.float().reshape(-1, 1) * self.input_scale * self.frequencies
        return self.embedding(torch.cat([angles.sin(), angles.cos()], dim=-1))


# --------------------------------------------------------------------------
# ScotGen
# --------------------------------------------------------------------------
class ScotGen(nn.Module):
    def __init__(
        self,
        hidden_size=1152,
        depth_dual=8,
        depth_single=20,
        num_heads=16,
        rope_axes=(8, 32, 32),      # index, row, column; must sum to hidden_size / num_heads
        mlp_ratio=4.0,
        latent_channels=64,         # KVAE-3D-2.0-t4s16 (measured 16 Nov 2026)
        latent_downsample=16,       # codec compression (image pixels per latent pixel)
        patch_size=2,               # 2 x 2 latent pixels per token = 32 x 32 image pixels
        text_embed_dim=2560,        # Qwen3-4B hidden size
        repa_dim=1024,              # DINOv2-L
        repa_block=None,            # block index to align; default about 35% depth
        time_axis=False,            # keep index 0, 1, 2, ... free for video frames: references sit below zero
    ):
        super().__init__()
        depth = depth_dual + depth_single
        if depth_single < 1:
            raise ValueError("depth_single must be at least 1")
        if sum(rope_axes) != hidden_size // num_heads or hidden_size % num_heads:
            raise ValueError("rope_axes must sum to hidden_size / num_heads")
        if repa_block is None:
            repa_block = max(round(depth * 0.35) - 1, 0)

        self.config = dict(
            version=MODEL_VERSION, hidden_size=hidden_size, depth_dual=depth_dual,
            depth_single=depth_single, num_heads=num_heads, rope_axes=list(rope_axes),
            mlp_ratio=mlp_ratio, latent_channels=latent_channels,
            latent_downsample=latent_downsample, patch_size=patch_size,
            text_embed_dim=text_embed_dim, repa_dim=repa_dim, repa_block=repa_block,
        )
        if time_axis:                       # only written when set, so a model made before this keeps its fingerprint
            self.config["time_axis"] = True
        self.time_axis = bool(time_axis)
        self.hidden_size = hidden_size
        self.latent_channels = latent_channels
        self.patch_size = patch_size
        self.text_embed_dim = text_embed_dim
        self.repa_block = repa_block
        self.token_pixels = latent_downsample * patch_size

        self.gradient_checkpointing = False
        self.use_repa = False       # flip on for training with DINOv2 targets
        self.attention = AttentionSettings()

        # ---- inputs ----
        self.patch_embed = nn.Conv2d(latent_channels, hidden_size,
                                     kernel_size=patch_size, stride=patch_size)
        self.reference_embed = nn.Parameter(torch.zeros(hidden_size))

        # LLM hidden states are large and uneven: normalise, then project.
        self.text_norm = nn.RMSNorm(text_embed_dim)
        self.text_projection = nn.Linear(text_embed_dim, hidden_size)
        self.pooled_text = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size),
        )

        self.rope = RotaryEmbedding(rope_axes)
        self.time_embedding = ScalarEmbedding(hidden_size, input_scale=1000.0)
        self.scale_embedding = ScalarEmbedding(hidden_size, input_scale=250.0)

        # One modulation for the whole network: 6 norm slots x (shift, scale, gate).
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * 3 * hidden_size))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)

        # ---- backbone ----
        self.dual_blocks = nn.ModuleList([
            DualStreamBlock(hidden_size, num_heads, mlp_ratio, self.attention)
            for _ in range(depth_dual)
        ])
        self.single_blocks = nn.ModuleList([
            SingleStreamBlock(hidden_size, num_heads, mlp_ratio, self.attention,
                              image_only_output=(i == depth_single - 1))
            for i in range(depth_single)
        ])

        # ---- heads ----
        self.repa_projector = nn.Sequential(      # training only
            nn.Linear(hidden_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, repa_dim),
        )
        self.final_norm = FinalAdaLayerNorm(hidden_size)
        self.output_projection = nn.Linear(hidden_size, latent_channels * patch_size ** 2)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    # -- settings ---------------------------------------------------------
    def enable_gradient_checkpointing(self, enabled=True):
        self.gradient_checkpointing = enabled

    def set_attention_chunks(self, train=0, inference=0):
        """Query chunk sizes for low-memory cards; 0 turns chunking off."""
        self.attention.train_query_chunk = train
        self.attention.inference_query_chunk = inference

    # -- helpers ----------------------------------------------------------
    def unpatchify(self, tokens, height, width):
        b = tokens.shape[0]
        p, c = self.patch_size, self.latent_channels
        x = tokens.reshape(b, height, width, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, c, height * p, width * p)

    @staticmethod
    def _column(value, batch, device):
        """int / float / [B] tensor -> float tensor [B, 1]."""
        value = torch.as_tensor(value, device=device, dtype=torch.float32).reshape(-1, 1)
        return value.expand(batch, 1)

    def _grid_positions(self, batch, height, width, index, row_offset, col_offset, scale):
        """[B, H*W, 3] positions (index, row, column) in native-token units."""
        device = self.rope.frequencies.device
        scale = self._column(scale, batch, device)
        rows = torch.arange(height, device=device, dtype=torch.float32)
        cols = torch.arange(width, device=device, dtype=torch.float32)
        rows = (rows + self._column(row_offset, batch, device)) * scale       # [B, H]
        cols = (cols + self._column(col_offset, batch, device)) * scale       # [B, W]

        shape = (batch, height, width)
        positions = torch.stack([
            torch.full(shape, float(index), device=device),
            rows[:, :, None].expand(shape),
            cols[:, None, :].expand(shape),
        ], dim=-1)
        return positions.reshape(batch, height * width, 3)

    def _text_positions(self, batch, length):
        device = self.rope.frequencies.device
        positions = torch.zeros(batch, length, 3, device=device)
        positions[..., 0] = TEXT_INDEX
        positions[..., 2] = torch.arange(length, device=device, dtype=torch.float32)
        return positions

    @staticmethod
    def _trim_text(text_tokens, text_mask):
        """Batch of one: drop right-padding instead of masking it."""
        if text_mask is None or text_tokens.shape[0] != 1:
            return text_tokens, text_mask
        keep = int(text_mask.sum())
        if keep == 0 or not bool(text_mask[0, :keep].all()):
            return text_tokens, text_mask
        return text_tokens[:, :keep], None

    # -- forward ----------------------------------------------------------
    def forward(
        self,
        x,                      # [B, C, H, W] noisy target latents
        text_tokens,            # [B, L, text_embed_dim]
        timestep,               # [B] in 0..1 (1 = clean)
        text_mask=None,         # [B, L] bool, True = real token
        references=None,        # [B, K, C, h, w] clean reference latents
        reference_mask=None,    # [B, K] bool, True = use this reference
        scale=1.0,              # view scale: 1 = native crop, 2 = image downscaled 2x, ...
        row_offset=0,           # crop origin in view tokens; int or [B]
        col_offset=0,
        use_repa=None,
    ):
        """
        Returns the predicted velocity. In training with REPA on it returns
        (velocity, repa_features) instead.
        """
        if text_mask is not None and text_mask.shape != text_tokens.shape[:2]:
            raise ValueError("text_mask must be [batch, text_length]")

        target = self.patch_embed(x)
        batch, _, height, width = target.shape
        device = target.device
        target_length = height * width

        image_tokens = target.flatten(2).transpose(1, 2)
        positions = [self._grid_positions(batch, height, width, 0, row_offset, col_offset, scale)]

        # ---- clean references join the image stream ----
        reference_valid = None
        if references is not None:
            if references.dim() != 5 or references.shape[0] != batch:
                raise ValueError("references must be [batch, K, C, h, w]")
            count = references.shape[1]
            grid = self.patch_embed(references.flatten(0, 1))
            ref_height, ref_width = grid.shape[-2:]
            per_reference = ref_height * ref_width
            tokens = grid.flatten(2).transpose(1, 2).reshape(batch, count * per_reference, -1)
            image_tokens = torch.cat([image_tokens, tokens + self.reference_embed], dim=1)

            for index in range(count):
                positions.append(
                    self._grid_positions(batch, ref_height, ref_width,
                                         TEXT_INDEX - 1 - index if self.time_axis else index + 1, 0, 0, 1.0)
                )
            if reference_mask is not None:
                reference_valid = reference_mask.to(device=device, dtype=torch.bool)
                reference_valid = reference_valid[:, :, None].expand(
                    batch, count, per_reference).reshape(batch, -1)
        image_length = image_tokens.shape[1]

        # ---- text ----
        text_tokens, text_mask = self._trim_text(text_tokens, text_mask)
        text_tokens = self.text_projection(self.text_norm(text_tokens))
        text_length = text_tokens.shape[1]
        if text_mask is None:
            pooled = text_tokens.mean(dim=1)
        else:
            weights = text_mask.to(device=device, dtype=text_tokens.dtype)[:, :, None]
            pooled = (text_tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        positions.append(self._text_positions(batch, text_length))
        cos, sin = self.rope(torch.cat(positions, dim=1))

        # ---- attention mask over [target | references | text] keys ----
        mask = None
        if text_mask is not None or reference_valid is not None:
            def ones(length):
                return torch.ones(batch, length, dtype=torch.bool, device=device)
            parts = [ones(target_length)]
            if image_length > target_length:
                parts.append(ones(image_length - target_length)
                             if reference_valid is None else reference_valid)
            parts.append(ones(text_length) if text_mask is None
                         else text_mask.to(device=device, dtype=torch.bool))
            mask = torch.cat(parts, dim=1)[:, None, None, :]

        # ---- conditioning ----
        log_scale = torch.log2(self._column(scale, batch, device))
        embedding = (
            self.time_embedding(timestep)
            + self.scale_embedding(log_scale)
            + self.pooled_text(pooled)
        )
        modulation = self.modulation(embedding).reshape(batch, 6, 3, self.hidden_size)

        capture_repa = (self.use_repa if use_repa is None else use_repa) and self.training
        checkpointed = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        repa_features = None
        index = 0

        def run(block, *arguments):
            if checkpointed:
                return checkpoint(block, *arguments, use_reentrant=False)
            return block(*arguments)

        for block in self.dual_blocks:
            image_tokens, text_tokens = run(block, image_tokens, text_tokens,
                                            modulation, cos, sin, mask)
            if capture_repa and index == self.repa_block:
                repa_features = self.repa_projector(image_tokens[:, :target_length])
            index += 1

        tokens = torch.cat([image_tokens, text_tokens], dim=1)
        for block in self.single_blocks:
            tokens = run(block, tokens, image_length, modulation, cos, sin, mask)
            if capture_repa and index == self.repa_block:
                repa_features = self.repa_projector(tokens[:, :target_length])
            index += 1

        tokens = self.final_norm(tokens[:, :target_length], embedding)
        output = self.unpatchify(self.output_projection(tokens), height, width)

        if capture_repa:
            return output, repa_features
        return output


# --------------------------------------------------------------------------
# Rectified Flow helpers
# --------------------------------------------------------------------------
def timestep_shift(tokens, token_pixels=32):
    """1.0 for a 1024 px view, 2.0 for 2048 px, 4.0 for a full 4K frame."""
    return max(math.sqrt(tokens) * token_pixels / SHIFT_BASE_PIXELS, 1.0)


def shift_timesteps(timestep, shift):
    """Push timesteps toward the noisy end (here t = 0 is noise, t = 1 is clean)."""
    return timestep / (shift - (shift - 1.0) * timestep)


def sample_timesteps(batch_size, tokens, token_pixels=32, generator=None):
    """Logit-normal, then shifted for the view size. Sampled on the CPU."""
    uniform = torch.sigmoid(torch.randn(batch_size, generator=generator))
    return shift_timesteps(uniform, timestep_shift(tokens, token_pixels))


def inference_timesteps(steps, tokens, token_pixels=32):
    """Sampling schedule from noise (0) to clean (1) with the training shift."""
    return shift_timesteps(torch.linspace(0.0, 1.0, steps + 1),
                           timestep_shift(tokens, token_pixels))


def create_flow_batch(clean_latents, token_pixels=32, patch_size=2, generator=None,
                      timestep=None):
    """
    x_t = t*x1 + (1-t)*x0,  target v = x1 - x0  (t=1 is clean).
    Noise and timesteps come from the CPU generator, so runs are reproducible
    on any device. Pass `timestep` to fix it (validation).
    """
    device = clean_latents.device
    batch, _, height, width = clean_latents.shape

    noise = torch.randn(clean_latents.shape, generator=generator).to(device)
    if timestep is None:
        tokens = (height // patch_size) * (width // patch_size)
        timestep = sample_timesteps(batch, tokens, token_pixels, generator)
    timestep = timestep.to(device)
    t = timestep.reshape(-1, 1, 1, 1)

    noisy_latents = t * clean_latents + (1 - t) * noise
    target_velocity = clean_latents - noise
    return noisy_latents, timestep, target_velocity


def repa_loss(student_features, teacher_features):
    """Negative cosine similarity, L2-normalised on both sides."""
    s = F.normalize(student_features, dim=-1)
    t = F.normalize(teacher_features, dim=-1)
    return -(s * t).sum(dim=-1).mean()


def architecture_fingerprint(model):
    """Short hash of every weight name and shape. Changes if the model changes."""
    layout = "".join(f"{name}:{tuple(p.shape)};" for name, p in model.state_dict().items())
    return hashlib.sha1(layout.encode()).hexdigest()[:12]


LORA_LEAF_NAMES = {"to_q", "to_k", "to_v", "to_out", "fc1", "fc2"}


def lora_target_names(model):
    return [
        name for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.split(".")[-1] in LORA_LEAF_NAMES
    ]


def get_device(name):
    """'auto' picks cuda, then directml, then cpu."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            import torch_directml
            return torch_directml.device()
        except ImportError:
            return torch.device("cpu")
    if name == "directml":
        import torch_directml
        return torch_directml.device()
    return torch.device(name)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
TINY = dict(hidden_size=128, depth_dual=2, depth_single=3, num_heads=4,
            rope_axes=(8, 12, 12), text_embed_dim=128, repa_dim=128)


def run_tests(quick=False, device_name="cpu"):
    torch.manual_seed(0)
    device = get_device(device_name)

    def build():
        return ScotGen(**TINY) if quick else ScotGen()

    model = build().to(device)
    text_dim = model.text_embed_dim
    total = sum(p.numel() for p in model.parameters())
    print(f"[1] Parameters: {total:,} | fingerprint {architecture_fingerprint(model)}")

    def rand(*shape):
        return torch.randn(*shape).to(device)

    text = rand(1, 16, text_dim)
    t = torch.tensor([0.5]).to(device)
    C, P = model.latent_channels, model.patch_size      # sizes below are in tokens

    def latent(batch, height, width):
        return rand(batch, C, height * P, width * P)

    # Shapes, including a non-square view.
    model.eval()
    sizes = [(16, 16), (24, 24), (16, 32)] + ([(64, 64)] if quick else [])
    shapes_ok = True
    with torch.no_grad():
        for h, w in sizes:
            out = model(latent(1, h, w), text, t)
            shapes_ok &= tuple(out.shape) == (1, C, h * P, w * P)
    print(f"[2] Output shapes correct for token grids {sizes} "
          f"({C} channels, patch {P}): {shapes_ok}")
    print(f"[3] Zero-init output max |x|: {out.abs().max().item():.3e}  (expect 0)")

    # Timestep shift: bigger views get more noise (lower mean t).
    generator = torch.Generator().manual_seed(0)
    views = (1024, 4096, 16384)
    means = [sample_timesteps(20000, n, 32, generator).mean().item() for n in views]
    print("[4] Shift for 1K / 2K / 4K views = "
          + " / ".join(f"{timestep_shift(n):.1f}" for n in views)
          + " | mean t = " + " / ".join(f"{m:.3f}" for m in means) + " (expect falling)")

    # REPA gating.
    latents = latent(1, 8, 8)
    model.train()
    with torch.no_grad():
        plain = model(latents, text, t)
        _, repa = model(latents, text, t, use_repa=True)
    model.eval()
    with torch.no_grad():
        eval_out = model(latents, text, t, use_repa=True)
    print(f"[5] REPA features {tuple(repa.shape)} (expect [1, 64, dim]) | "
          f"off in training: {isinstance(plain, torch.Tensor)} | "
          f"ignored in eval: {isinstance(eval_out, torch.Tensor)}")

    names = lora_target_names(model)
    print(f"[6] LoRA target layers: {len(names)} (e.g. {names[0]})")

    # Train a few steps with everything switched on, so later checks see a live model.
    model.train()
    model.enable_gradient_checkpointing()
    clean = latent(2, 8, 8)
    texts = rand(2, 16, text_dim)
    refs = rand(2, 3, C, 4 * P, 4 * P)
    ref_mask = torch.tensor([[True, True, True], [True, False, True]]).to(device)
    scales = torch.tensor([1.0, 2.0]).to(device)
    noisy, ts, target = create_flow_batch(clean, model.token_pixels, P)
    opt = torch.optim.SGD(model.parameters(), lr=3e-2)
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        prediction, features = model(noisy, texts, ts, references=refs,
                                     reference_mask=ref_mask, scale=scales, use_repa=True)
        loss = F.mse_loss(prediction, target) + 0.5 * repa_loss(features, rand(2, 64, features.shape[-1]))
        loss.backward()
        if step == 0:
            first = loss.item()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        opt.step()
    gates = max(b.image_norm1.table.grad.abs().max().item() for b in model.dual_blocks)
    print(f"[7] Loss {first:.4f} -> {loss.item():.4f} | parameters with no gradient: "
          f"{len(missing)} (expect 0) | gate gradient {gates:.2e} (expect non-zero)")

    # Open every gate and randomise the output head, so the checks below compare
    # real signal, not the near-zero output of a model three steps from init.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("table"):
                parameter[2] += 1.0
        model.output_projection.weight.normal_(std=0.02)

    model.eval()
    model.enable_gradient_checkpointing(False)

    def out(**overrides):
        arguments = dict(text_mask=None, references=None, reference_mask=None, scale=1.0,
                         row_offset=0, col_offset=0)
        arguments.update(overrides)
        with torch.no_grad():
            return model(arguments.pop("x", noisy[:1]), arguments.pop("text", texts[:1]),
                         ts[:1], **arguments)

    base = out()

    # Chunked attention gives the same answer as plain attention.
    model.set_attention_chunks(16, 16)
    chunked = out(references=refs[:1])
    model.set_attention_chunks(0, 0)
    print(f"[8] Chunked vs plain attention: diff "
          f"{(chunked - out(references=refs[:1])).abs().max().item():.2e} (expect ~0)")

    # What should and should not change the output.
    def changed(other):
        return (other - base).abs().max().item()

    print(f"[9] Output changes with: caption order {changed(out(text=texts[:1].flip(1))):.1e}, "
          f"references {changed(out(references=refs[:1])):.1e}, "
          f"view scale {changed(out(scale=2.0)):.1e}, "
          f"crop position {changed(out(row_offset=5, col_offset=9)):.1e} (expect all > 0)")

    # A masked-out reference must behave exactly as if it was never passed.
    keep = torch.tensor([[True, False, True]]).to(device)
    masked = out(references=refs[:1], reference_mask=keep)
    blanked = torch.cat([refs[:1, :1], torch.zeros_like(refs[:1, :1]), refs[:1, 2:]], dim=1)
    unmasked = out(references=refs[:1])
    print(f"[10] Masked reference: content does not matter, diff "
          f"{(masked - out(references=blanked, reference_mask=keep)).abs().max().item():.2e} "
          f"(expect 0) | masking changes the output by "
          f"{(masked - unmasked).abs().max().item():.1e} (expect > 0)")

    # Padding: batch of one trims it, larger batches mask it; both match unpadded text.
    padded = torch.cat([texts[:1], rand(1, 8, text_dim)], dim=1)
    text_mask = torch.cat([torch.ones(1, 16), torch.zeros(1, 8)], dim=1).bool().to(device)
    trim_diff = changed(out(text=padded, text_mask=text_mask))
    with torch.no_grad():
        pair = model(noisy[:1].repeat(2, 1, 1, 1), padded.repeat(2, 1, 1), ts[:1].repeat(2),
                     text_mask=text_mask.repeat(2, 1))
    print(f"[11] Padded text: trimmed diff {trim_diff:.2e}, masked diff "
          f"{(pair[:1] - base).abs().max().item():.2e} (expect ~0)")

    # Per-sample crop offsets and scales equal running each sample alone.
    rows, cols = torch.tensor([3, 11]).to(device), torch.tensor([0, 7]).to(device)
    with torch.no_grad():
        together = model(noisy, texts, ts, row_offset=rows, col_offset=cols, scale=scales)
        apart = torch.cat([
            model(noisy[i:i + 1], texts[i:i + 1], ts[i:i + 1], row_offset=int(rows[i]),
                  col_offset=int(cols[i]), scale=float(scales[i]))
            for i in range(2)
        ])
    print(f"[12] Batched offsets and scales vs one at a time: diff "
          f"{(together - apart).abs().max().item():.2e} (expect ~0)")

    # State dict round trip (old model is freed first to keep RAM low).
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "scotgen.pt")
        torch.save(model.state_dict(), path)
        del model, opt, loss, prediction, features
        clone = build()
        clone.load_state_dict(torch.load(path, map_location="cpu"))
    clone.to(device).eval()
    with torch.no_grad():
        diff = (clone(noisy[:1], texts[:1], ts[:1]) - base).abs().max().item()
    print(f"[13] State dict round trip: diff {diff:.2e} (expect 0), "
          f"output non-zero: {base.abs().max().item() > 0}")
    # A model made to go on to video: the same weights, with references moved below zero on the index axis so
    # that frames 0, 1, 2, ... have it to themselves. Without references nothing changes; with them, it does.
    timed = ScotGen(**{**(TINY if quick else {}), "time_axis": True})
    timed.load_state_dict(clone.state_dict())
    timed.to(device).eval()
    assert timed.config.get("time_axis") is True and "time_axis" not in clone.config
    assert architecture_fingerprint(timed) == architecture_fingerprint(clone)
    with torch.no_grad():
        same = (timed(noisy[:1], texts[:1], ts[:1]) - base).abs().max().item()
        moved = (timed(noisy[:1], texts[:1], ts[:1], references=refs[:1])
                 - clone(noisy[:1], texts[:1], ts[:1], references=refs[:1])).abs().max().item()
    assert same < 1e-5, same
    print(f"[14] Time axis: no references diff {same:.2e} (expect 0), references moved off it {moved:.1e}")
    print("All checks finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lora-targets", metavar="PATH",
                        help="write the LoRA layer-name list and exit")
    args = parser.parse_args()

    if args.lora_targets:
        targets = lora_target_names(ScotGen(**TINY) if args.quick else ScotGen())
        os.makedirs(os.path.dirname(args.lora_targets) or ".", exist_ok=True)
        with open(args.lora_targets, "w") as handle:
            handle.write("\n".join(targets) + "\n")
        print(f"Wrote {len(targets)} layer names to {args.lora_targets}")
    else:
        run_tests(quick=args.quick, device_name=args.device)
