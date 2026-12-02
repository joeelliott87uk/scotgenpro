"""
ScotGen trainer. One code path for every card; a hardware profile
(configs/*.yaml) decides how it runs.

    optimizer_device: gpu   AdamW and EMA on the GPU. For 24 GB+ cards.
    optimizer_device: cpu   Master weights, AdamW moments and EMA in system
                            RAM; the GPU holds weights + gradients only.
                            One GPU<->CPU round trip per optimiser step.

Checkpoints are identical in both modes, so a run can move between cards.

Run:
    python -m scotgen.train --adamw-check
    python -m scotgen.train --self-test
    python -m scotgen.train --config configs/a40.yaml --model configs/models/scotgen_s.yaml
    python -m scotgen.train --config configs/a40.yaml --model configs/models/scotgen_s.yaml --new-wave
"""

import argparse
import contextlib
import inspect
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from scotgen.model import (
    TINY, ScotGen, architecture_fingerprint, create_flow_batch, get_device, repa_loss,
)
from scotgen.report import Reporter
from scotgen.storage import CheckpointSync


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class TrainConfig:
    # ---- hardware profile (defaults are the low-memory settings) ----
    device: str = "auto"                    # auto, cuda, directml, cpu
    optimizer_device: str = "cpu"           # cpu (offloaded) or gpu
    precision: str = "fp32"                 # fp32 or bf16 (cuda only)
    gradient_checkpointing: bool = True
    # Set when the owner turned the memory saving off for a run whose card settings have it on: if the card then runs
    # out of memory, the saving is turned back on (and stays on) before any batch is made smaller.
    checkpoint_fallback: bool = False
    checkpoint_above_tokens: int = 0        # if set: checkpoint only micro-batches with more
                                            # image tokens than this (big views), not small ones
    attention_chunk_train: int = 512        # 0 = no chunking
    attention_chunk_inference: int = 1024
    batch_tokens: int = 0                   # image tokens per micro-batch; 0 = one crop
    cards: int = 1                          # cards on this machine to train on at once; 1 is the ordinary way
    card_gb: int = 0                        # the card memory these settings were written for; 0 = not stated
    cpu_threads: int = 0                    # 0 = PyTorch default
    rest_ratio: float = 0.0                 # idle time per micro-step, as a fraction of
                                            # its run time (0.25 = card rests 20% of the time)

    run_dir: str = "runs/foundation"

    # ---- data ----
    crop_tiers: dict = field(default_factory=lambda: {"XS": 64, "S": 128, "M": 192, "L": 256})
    crop_mix: dict = field(default_factory=lambda: {"XS": 0.35, "S": 0.4, "M": 0.15, "L": 0.1})
    dataset: int = 0                        # frozen dataset version from Data Hearth; 0 = placeholder data
    sample_every: int = 1000                # draw the Training Diary pictures every this many steps; 0 = never
    sample_full_every: int = 2000           # also draw a couple at 2K and native 4K this often (and at a session's end)
    sample_full_prompts: int = 2            # how many of the prompts get the full-size treatment
    data_dir: str = "/workspace/data"       # where the dataset is kept on this machine
    caption_dropout: float = 0.1
    # Share of captions cut to their opening part, so brief prompts work as well as long ones.
    short_caption_share: float = 0.25
    # Reference images: the share of batches that carry them (0 = off), the most per photo,
    # and the side of each in tokens (16 = a 512 px picture, 256 more tokens).
    reference_share: float = 0.0
    reference_count: int = 4
    reference_side: int = 16

    # ---- AdamW ----
    lr: float = 1e-4
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    accumulation_steps: int = 32            # micro-batches per optimiser step
    # The fewest photos an update learns from. A big view fills the card with one photo, so a step made of big
    # views would learn from only `accumulation_steps` photos and jump about; with this set, more micro-batches are
    # gathered for such a step until it has seen this many (up to eight times the usual). 0 = off.
    photos_per_step: int = 0
    # Small views first: for this many steps from the start of a run the mix of view sizes leans to the two
    # smallest and moves steadily to the profile's own mix. A model learns what things are from small whole
    # pictures many times quicker than from big crops, and fine detail is wasted on one that cannot yet draw. 0 = off.
    small_first_steps: int = 0
    # The largest view this run trains on, in pixels along a square's side: 512, 1024, 2048 or 4096. 0 = every size.
    # The first stage of a model made from nothing is run at 512: it learns what things are and where they go from
    # about four times as many photos an hour as at 1024, and nothing it learns there is undone by the later stages.
    largest_view: int = 0

    # ---- Warmup-Stable-Decay, in optimiser steps, restarted every wave ----
    warmup_steps: int = 50
    stable_steps: int = 1200
    decay_steps: int = 250
    final_lr_scale: float = 0.1

    ema_decay: float = 0.999
    repa_weights: tuple = (0.5, 0.3, 0.3, 0.15)     # wave 1, 2, 3, then later waves

    # ---- safety ----
    nan_lr_cut: float = 0.8
    max_consecutive_failures: int = 3

    # ---- checkpoints and validation, in optimiser steps ----
    checkpoint_every: int = 25
    keep_checkpoints: int = 3
    validate_every: int = 25
    native_validate_every: int = 250        # steps between checks at the stage's own full size (a few photos; far dearer than the quick check). 0 = never

    save: bool = True                       # False: no checkpoints are written (the memorising test keeps nothing)
    stop_at_fall: float = 0.0               # stop once the loss is this share of where it began (the memorising test)

    model_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.optimizer_device not in ("cpu", "gpu"):
            raise ValueError("optimizer_device must be 'cpu' or 'gpu'")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("precision must be 'fp32' or 'bf16'")
        unknown = set(self.crop_mix) - set(self.crop_tiers)
        if unknown:
            raise ValueError(f"crop_mix names tiers not in crop_tiers: {sorted(unknown)}")

    @property
    def wave_steps(self):
        return self.warmup_steps + self.stable_steps + self.decay_steps


def load_config(path):
    """A profile: .yaml or .json whose keys are TrainConfig fields."""
    text = Path(path).read_text()
    if str(path).endswith((".yaml", ".yml")):
        import yaml
        values = yaml.safe_load(text) or {}
    else:
        values = json.loads(text)
    return TrainConfig(**values)


# Settings the owner may change for a run from the start form, each with the range it is allowed.
# The lab holds the same list (lab/api/app/machines.py), with the words the form shows.
OWNER_SETTINGS = {
    "lr": (1e-6, 1e-2), "weight_decay": (0.0, 0.5), "accumulation_steps": (1, 256), "batch_tokens": (1024, 65536),
    "ema_decay": (0.9, 0.99999), "warmup_steps": (0, 5000), "decay_steps": (0, 20000), "max_grad_norm": (0.1, 10.0),
    "caption_dropout": (0.0, 0.5), "short_caption_share": (0.0, 1.0), "sample_every": (0, 5000),
    "checkpoint_every": (5, 5000), "validate_every": (5, 5000), "native_validate_every": (0, 20000),
    "photos_per_step": (0, 1024), "small_first_steps": (0, 20000), "sample_full_every": (0, 20000),
    "largest_view": (0, 4096),
    # 1: parts of each step are worked out twice so less has to be held in memory (needed for the biggest pictures).
    # 0: everything is held, which is quicker where the card has the room.
    "gradient_checkpointing": (0, 1),
}


def apply_settings(cfg, pairs):
    """`pairs` are "name=value" strings from the start form. Unknown names and values out of range stop the run."""
    for pair in pairs or []:
        name, _, value = pair.partition("=")
        if name not in OWNER_SETTINGS:
            raise SystemExit(f"{name} is not a setting that can be changed for a run.")
        low, high = OWNER_SETTINGS[name]
        number = float(value)
        if not low <= number <= high:
            raise SystemExit(f"{name} must be between {low:g} and {high:g}, not {value}.")
        if name == "gradient_checkpointing":
            wanted = bool(round(number))
            if not wanted and (cfg.gradient_checkpointing or cfg.checkpoint_above_tokens):
                cfg.checkpoint_fallback = True          # the card's own settings wanted it on: it can come back if needed
                cfg.checkpoint_above_tokens = 0
            cfg.gradient_checkpointing = wanted
            continue
        setattr(cfg, name, int(round(number)) if isinstance(getattr(cfg, name), int) else number)
    return cfg


def load_model_file(cfg, path):
    """A model size file (configs/models/*.yaml): keys are ScotGen(...) arguments."""
    import yaml
    cfg.model_kwargs = {**(yaml.safe_load(Path(path).read_text()) or {}), **cfg.model_kwargs}
    return cfg


def model_setting(cfg, name):
    """A ScotGen constructor value: the profile's override, else the model default."""
    if name in cfg.model_kwargs:
        return cfg.model_kwargs[name]
    return inspect.signature(ScotGen).parameters[name].default


def wave_shape(length):
    """
    A wave of `length` steps in the usual proportions: a thirtieth warming up (at least 50
    steps), a sixth winding down, the rest at the full learning rate.
    """
    warmup = max(50, round(length / 30))
    decay = max(1, round(length / 6))
    return [warmup, max(length - warmup - decay, 1), decay]


LATENT_PIXELS = 16                  # one latent cell is 16 x 16 pixels of the photo


def sizes_allowed(cfg, mix=None):
    """
    The mix with every size above `largest_view` taken out. If that leaves nothing (the profile gives the sizes
    that fit no share of their own, as it does for 512 px), the largest size that fits is used alone.
    """
    mix = dict(cfg.crop_mix if mix is None else mix)
    if not cfg.largest_view:
        return mix
    fits = [name for name in cfg.crop_tiers if cfg.crop_tiers[name] * LATENT_PIXELS <= cfg.largest_view]
    if not fits:
        raise SystemExit(f"No view size is as small as {cfg.largest_view} px. The smallest this profile has is "
                         f"{min(cfg.crop_tiers.values()) * LATENT_PIXELS} px.")
    kept = {name: (float(mix.get(name, 0.0)) if name in fits else 0.0) for name in cfg.crop_tiers}
    if sum(kept.values()) <= 0:
        kept[max(fits, key=lambda name: cfg.crop_tiers[name])] = 1.0
    return kept


def view_mix(cfg, step):
    """
    The mix of view sizes at a step. From step 1 to `small_first_steps` it moves from the two smallest sizes
    alone to the profile's own mix; after that (or with it off) it is the profile's mix. Sizes above
    `largest_view` are left out throughout.
    """
    if cfg.largest_view:
        return sizes_allowed(cfg)
    if not cfg.small_first_steps or step > cfg.small_first_steps:
        return dict(cfg.crop_mix)
    smallest = sorted((name for name in cfg.crop_mix if cfg.crop_mix[name] > 0), key=lambda name: cfg.crop_tiers[name])[:2]
    small_total = sum(cfg.crop_mix[name] for name in smallest) or 1.0
    whole_total = sum(cfg.crop_mix.values()) or 1.0
    along = (step - 1) / cfg.small_first_steps
    return {name: (1 - along) * (cfg.crop_mix[name] / small_total if name in smallest else 0.0)
            + along * cfg.crop_mix[name] / whole_total for name in cfg.crop_mix}


def learning_rate(cfg, wave_step):
    """wave_step counts optimiser steps inside the current wave, from 1."""
    if wave_step <= cfg.warmup_steps:
        return cfg.lr * wave_step / cfg.warmup_steps
    if wave_step <= cfg.warmup_steps + cfg.stable_steps:
        return cfg.lr
    progress = (wave_step - cfg.warmup_steps - cfg.stable_steps) / max(cfg.decay_steps, 1)
    return cfg.lr * (1.0 - (1.0 - cfg.final_lr_scale) * min(progress, 1.0))


def repa_weight(cfg, wave):
    """wave counts from 1."""
    return cfg.repa_weights[min(wave, len(cfg.repa_weights)) - 1]


def autocast(cfg, device):
    if cfg.precision == "bf16":
        if device.type not in ("cuda", "cpu"):
            raise ValueError("precision 'bf16' needs a cuda device")
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def checkpointing_label(cfg):
    if cfg.checkpoint_above_tokens:
        return f"above {cfg.checkpoint_above_tokens} tokens"
    return "on" if cfg.gradient_checkpointing else "off"


def build_model(cfg, device):
    model = ScotGen(**cfg.model_kwargs)
    model.train()
    model.enable_gradient_checkpointing(cfg.gradient_checkpointing)
    model.set_attention_chunks(cfg.attention_chunk_train, cfg.attention_chunk_inference)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return model.to(device)


# ============================================================
# OPTIMISERS  (same interface, same checkpoint format)
# ============================================================

def parameter_groups(named_parameters, weight_decay):
    """Weight decay on weight matrices only (not biases, norm gains or AdaLN tables)."""
    decay, no_decay = [], []
    for name, parameter in named_parameters:
        is_matrix = parameter.ndim >= 2 and not name.endswith("table")
        (decay if is_matrix else no_decay).append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class GpuAdamW:
    """AdamW with everything on the training device."""

    location = "gpu"

    def __init__(self, model, cfg):
        self.named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.parameters = [p for _, p in self.named]
        self.optimizer = torch.optim.AdamW(
            parameter_groups(self.named, cfg.weight_decay),
            lr=cfg.lr, betas=cfg.betas, eps=cfg.eps,
            fused=self.parameters[0].device.type == "cuda",
        )
        self.parameter_count = sum(p.numel() for p in self.parameters)
        self._stash = None

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, lr, max_grad_norm):
        start = time.perf_counter()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(self.parameters, max_grad_norm))
        if not math.isfinite(gradient_norm):
            self.zero_grad()
            return float("nan"), {}
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        return gradient_norm, {"adamw_s": time.perf_counter() - start}

    @torch.no_grad()
    def push(self, weights=None):
        """push(weights) swaps them in (e.g. EMA for validation); push() swaps training weights back."""
        if weights is not None:
            self._stash = [p.detach().clone() for p in self.parameters]
            for name, parameter in self.named:
                parameter.copy_(weights[name])
        elif self._stash is not None:
            for parameter, saved in zip(self.parameters, self._stash):
                parameter.copy_(saved)
            self._stash = None

    def weights(self):
        return {name: parameter.detach() for name, parameter in self.named}

    def state_dict(self):
        return self.optimizer.state_dict()

    @torch.no_grad()
    def load(self, weights, optimizer_state=None):
        for name, parameter in self.named:
            parameter.copy_(weights[name])
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)


class CPUOffloadedAdamW:
    """
    AdamW whose master weights and moments stay in system RAM. PyTorch's own
    AdamW does the update on the CPU; the GPU only holds weights + gradients.
    """

    location = "cpu"

    def __init__(self, model, cfg):
        self.entries = []               # (name, gpu_parameter, cpu_master)
        for name, gpu_parameter in model.named_parameters():
            if gpu_parameter.requires_grad:
                master = nn.Parameter(gpu_parameter.detach().to("cpu", copy=True))
                self.entries.append((name, gpu_parameter, master))

        self.optimizer = torch.optim.AdamW(
            parameter_groups([(n, m) for n, _, m in self.entries], cfg.weight_decay),
            lr=cfg.lr, betas=cfg.betas, eps=cfg.eps,
        )
        self.parameter_count = sum(m.numel() for _, _, m in self.entries)

    def zero_grad(self):
        for _, gpu_parameter, _ in self.entries:
            gpu_parameter.grad = None

    @torch.no_grad()
    def step(self, lr, max_grad_norm):
        start = time.perf_counter()

        active = []
        squared = 0.0
        for entry in self.entries:
            _, gpu_parameter, master = entry
            if gpu_parameter.grad is None:
                master.grad = None
                continue
            master.grad = gpu_parameter.grad.to("cpu")
            gpu_parameter.grad = None            # free VRAM straight away
            squared += float(torch.linalg.vector_norm(master.grad)) ** 2
            active.append(entry)

        gradient_norm = math.sqrt(squared) if math.isfinite(squared) else float("nan")
        transferred = time.perf_counter()

        if not math.isfinite(gradient_norm):
            for _, _, master in active:
                master.grad = None
            return float("nan"), {}

        # Same rule as torch.nn.utils.clip_grad_norm_, applied to the CPU copy.
        scale = min(1.0, max_grad_norm / (gradient_norm + 1e-6))
        if scale < 1.0:
            for _, _, master in active:
                master.grad.mul_(scale)

        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        updated = time.perf_counter()

        for _, gpu_parameter, master in active:
            gpu_parameter.copy_(master.to(gpu_parameter.device))
            master.grad = None

        return gradient_norm, {
            "grad_to_cpu_s": transferred - start,
            "adamw_s": updated - transferred,
            "weights_to_gpu_s": time.perf_counter() - updated,
        }

    @torch.no_grad()
    def push(self, weights=None):
        """Copy CPU weights onto the GPU model: the masters, or e.g. EMA weights."""
        for name, gpu_parameter, master in self.entries:
            source = master if weights is None else weights[name]
            gpu_parameter.copy_(source.to(gpu_parameter.device))

    def weights(self):
        return {name: master.detach() for name, _, master in self.entries}

    def state_dict(self):
        return self.optimizer.state_dict()

    @torch.no_grad()
    def load(self, weights, optimizer_state=None):
        for name, _, master in self.entries:
            master.copy_(weights[name])
        self.push()
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)


def make_optimizer(model, cfg):
    return (GpuAdamW if cfg.optimizer_device == "gpu" else CPUOffloadedAdamW)(model, cfg)


class Ema:
    """EMA of the optimiser's weights, kept wherever those weights live."""

    def __init__(self, optimizer, decay=0.999):
        self.decay = decay
        self.updates = 0
        self.shadow = {name: w.clone() for name, w in optimizer.weights().items()}

    @torch.no_grad()
    def update(self, optimizer):
        self.updates += 1
        # Warm-up so early evaluations are not stuck at the random init.
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for name, weight in optimizer.weights().items():
            self.shadow[name].lerp_(weight, 1.0 - decay)

    def state_dict(self):
        return {"shadow": self.shadow, "updates": self.updates}

    @torch.no_grad()
    def load_state_dict(self, state):
        self.updates = state["updates"]
        for name, shadow in self.shadow.items():
            shadow.copy_(state["shadow"][name])


# ============================================================
# DATA
# ============================================================

class SyntheticSource:
    """
    Stand-in for the cache loader, and the interface that loader must offer.
    Everything is returned on the CPU.

        train_batch(batch_tokens) -> {
            "latents":        [B, C, H, W]  views, one size per batch,
            "text":           [B, L, D]     text-encoder tokens,
            "text_mask":      [B, L] bool   only if captions were padded,
            "dino":           [B, tokens, repa_dim] or None, matching each view,
            "row_offset", "col_offset": [B] view origin in view tokens,
            "scale":          [B] 1 = native crop, 2 = image downscaled 2x, ...
            "references":     [B, K, C, h, w] clean reference latents, optional,
            "reference_mask": [B, K] bool, optional,
        }
        B = max(1, batch_tokens // image tokens in one view).

        validation_batches() -> list of the same dicts (held-out images)
        null_text [1, L0, D]: the empty caption

    Random choices use the global torch RNG so a resumed run continues the
    exact same sequence.
    """

    def __init__(self, images=8, latent_size=32, crop_sizes=(16,), crop_weights=None,
                 text_dim=2560, text_length=12, repa_dim=1024, latent_channels=64,
                 patch=2, references=0, reference_size=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.size, self.patch, self.images = latent_size, patch, images
        self.crop_sizes = tuple(crop_sizes)
        self.crop_weights = crop_weights            # None = equal chance per size
        self.references = references
        tokens = latent_size // patch
        total = images + 2                          # the last two are held out

        self.latents = torch.randn(total, latent_channels, latent_size, latent_size, generator=g)
        self.text = torch.randn(total, text_length, text_dim, generator=g)
        self.dino = torch.randn(total, tokens, tokens, repa_dim, generator=g)
        self.reference_pool = torch.randn(
            total, max(references, 1), latent_channels, reference_size, reference_size,
            generator=g,
        )
        self.null_text = torch.zeros(1, 1, text_dim)

    def _batch(self, indices, size, tops, lefts, drop_references=False):
        p = self.patch
        latents, dino = [], []
        for index, top, left in zip(indices.tolist(), tops.tolist(), lefts.tolist()):
            latents.append(self.latents[index, :, top:top + size, left:left + size])
            crop = self.dino[index, top // p:(top + size) // p, left // p:(left + size) // p]
            dino.append(crop.reshape(-1, crop.shape[-1]))
        batch = {
            "latents": torch.stack(latents),
            "text": self.text[indices],
            "dino": torch.stack(dino),
            "row_offset": tops // p,
            "col_offset": lefts // p,
            "scale": torch.ones(len(indices)),
        }
        if self.references:
            batch["references"] = self.reference_pool[indices]
            mask = torch.ones(len(indices), self.references, dtype=torch.bool)
            if drop_references:                     # train with a varying number present
                mask = torch.rand(mask.shape) < 0.7
            batch["reference_mask"] = mask
        return batch

    def set_mix(self, mix):
        """Synthetic data has no named sizes: nothing to lean."""

    def train_batch(self, batch_tokens=0):
        if self.crop_weights is None:
            choice = int(torch.randint(len(self.crop_sizes), ()))
        else:
            choice = int(torch.multinomial(torch.tensor(self.crop_weights), 1))
        size = self.crop_sizes[choice]

        # Captions share the sequence with the picture, so they count against the budget too.
        batch = max(1, batch_tokens // ((size // self.patch) ** 2 + self.text.shape[1]))
        positions = (self.size - size) // self.patch + 1
        indices = torch.randint(self.images, (batch,))
        tops = torch.randint(positions, (batch,)) * self.patch
        lefts = torch.randint(positions, (batch,)) * self.patch
        return self._batch(indices, size, tops, lefts, drop_references=True)

    def validation_batches(self):
        zero = torch.zeros(1, dtype=torch.long)
        return [self._batch(torch.tensor([self.images + i]), self.size, zero, zero)
                for i in range(2)]


def make_synthetic_source(cfg, text_length=128, tiers=None, mix=None, references=0,
                          reference_size=32):
    """Random data shaped like the real thing, sized from the profile and the model."""
    tiers = cfg.crop_tiers if tiers is None else tiers
    mix = cfg.crop_mix if mix is None else mix
    names = [name for name in tiers if mix.get(name, 0) > 0] or list(tiers)
    return SyntheticSource(
        latent_size=max(tiers.values()),
        crop_sizes=[tiers[name] for name in names],
        crop_weights=[mix.get(name, 1.0) for name in names],
        text_dim=model_setting(cfg, "text_embed_dim"), text_length=text_length,
        repa_dim=model_setting(cfg, "repa_dim"),
        latent_channels=model_setting(cfg, "latent_channels"),
        patch=model_setting(cfg, "patch_size"),
        references=references, reference_size=reference_size,
    )


def caption_dropout(batch, source, probability):
    """Swap some captions for the empty caption (needed for guidance at inference)."""
    text, mask = batch["text"], batch.get("text_mask")
    if probability <= 0:
        return text, mask

    drop = torch.rand(text.shape[0]) < probability
    if not drop.any():
        return text, mask
    if text.shape[0] == 1:
        return source.null_text, None

    length = source.null_text.shape[1]
    text = text.clone()
    mask = torch.ones(text.shape[:2], dtype=torch.bool) if mask is None else mask.clone()
    text[drop] = 0
    text[drop, :length] = source.null_text[0]
    mask[drop] = False
    mask[drop, :length] = True
    return text, mask


def model_inputs(batch, device):
    """The optional conditioning a batch may carry, moved to the device."""
    def moved(key):
        value = batch.get(key)
        return None if value is None else value.to(device)

    return dict(
        references=moved("references"), reference_mask=moved("reference_mask"),
        scale=batch.get("scale", 1.0),
        row_offset=batch.get("row_offset", 0), col_offset=batch.get("col_offset", 0),
    )


# ============================================================
# ONE MICRO-STEP
# ============================================================

def micro_step(model, batch, source, cfg, device, repa_w):
    text, mask = caption_dropout(batch, source, cfg.caption_dropout)

    if cfg.checkpoint_above_tokens:
        count, _, height, width = batch["latents"].shape
        # Everything in the sequence costs memory: the picture's tokens, the caption's, and any references'.
        extra = 0
        if batch.get("references") is not None:
            slots, _, ref_height, ref_width = batch["references"].shape[1:]
            extra = slots * (ref_height // model.patch_size) * (ref_width // model.patch_size)
        tokens = count * ((height // model.patch_size) * (width // model.patch_size) + text.shape[1] + extra)
        model.enable_gradient_checkpointing(tokens > cfg.checkpoint_above_tokens)

    # Logit-normal timesteps, shifted by view size, drawn on the CPU.
    noisy, timestep, target = create_flow_batch(
        batch["latents"], model.token_pixels, model.patch_size
    )
    teacher = batch.get("dino")
    use_repa = repa_w > 0 and teacher is not None

    with autocast(cfg, device):
        output = model(
            noisy.to(device), text.to(device), timestep.to(device),
            text_mask=None if mask is None else mask.to(device),
            use_repa=use_repa, **model_inputs(batch, device),
        )

    if use_repa:
        prediction, features = output
        repa = repa_loss(features.float(), teacher.to(device))
    else:
        prediction, repa = output, None

    flow = F.mse_loss(prediction.float(), target.to(device))
    loss = flow if repa is None else flow + repa_w * repa
    return loss, flow.detach(), None if repa is None else repa.detach()


def room_scale(written_for_gb, card_gb, held_gb):
    """
    How much bigger a micro-batch can start on a card with more memory than the settings were written for. What the
    model, optimiser and averaged copy hold is the same on any card; the room left over for a step's work is what
    grows, and batches grow with it, less 15% kept back. 1.0 on the card the settings were written for, or a smaller one.
    """
    if not written_for_gb or card_gb < written_for_gb * 1.15:
        return 1.0
    room, usual = card_gb - held_gb, written_for_gb - held_gb
    if usual < 4:                                   # the settings' own card barely held the model: nothing sound to scale from
        return 1.0
    return max(1.0, round(min(3.0, room / usual * 0.85), 2))


class Cards:
    """
    Training on several cards of one machine at once. It is optional: with one card this does nothing at all.

    Each extra card holds a copy of the model. For an update, the micro-batches are dealt out between the cards
    and worked through at the same time; the corrections each card found are then added together on the first
    card, which makes the one update, exactly as if a single card had done every micro-batch itself. The copies
    are brought back in line with the first card before the next update.

    More cards get through more photos in the same time. They do not make a bigger picture fit: one micro-batch
    still has to fit on one card.
    """

    def __init__(self, model, cfg, device, log=print):
        import copy
        self.models, self.devices = [model], [device]
        wanted = max(1, int(cfg.cards))
        if wanted > 1:
            if device.type == "cuda":
                have = torch.cuda.device_count()
                if have < wanted:
                    log(f"{wanted} cards were asked for and this machine has {have}: using {have}.")
                extra = [torch.device(f"cuda:{index}") for index in range(1, min(wanted, have))]
            else:
                extra = [device] * (wanted - 1)             # the processor standing in for cards, for the checks
            for place in extra:
                self.models.append(copy.deepcopy(model).to(place))
                self.devices.append(place)
            log(f"Training on {len(self.models)} cards at once.")

    def __len__(self):
        return len(self.models)

    def line_up(self):
        """The copies take the first card's weights, as they stand after the last update."""
        with torch.no_grad():
            for copy_ in self.models[1:]:
                for theirs, ours in zip(copy_.parameters(), self.models[0].parameters()):
                    theirs.copy_(ours)
                    theirs.grad = None

    def gather(self, batches, source, cfg, repa_w):
        """
        Work through this update's micro-batches across the cards. Returns (flow, repa, photos, failure): the
        summed losses as plain numbers, and why it failed if it did (the update is then dropped whole).
        """
        from concurrent.futures import ThreadPoolExecutor
        micros = len(batches)
        self.line_up()

        def work(index):
            model, device = self.models[index], self.devices[index]
            flow_sum, repa_sum, photos = 0.0, None, 0
            try:
                for batch in batches[index::len(self.models)]:
                    loss, flow, repa = micro_step(model, batch, source, cfg, device, repa_w)
                    if not math.isfinite(loss.item()):
                        return "non-finite loss"
                    (loss / micros).backward()
                    flow_sum += flow.item()
                    if repa is not None:
                        repa_sum = (repa_sum or 0.0) + repa.item()
                    photos += batch["latents"].shape[0]
            except torch.OutOfMemoryError:
                return "out of memory"
            return flow_sum, repa_sum, photos

        with ThreadPoolExecutor(max_workers=len(self.models)) as pool:
            results = list(pool.map(work, range(len(self.models))))
        failure = next((result for result in results if isinstance(result, str)), None)
        if failure is not None:
            for model in self.models:
                for parameter in model.parameters():
                    parameter.grad = None
            return None, None, 0, failure
        # What each copy found is added to what the first card found.
        for copy_ in self.models[1:]:
            for theirs, ours in zip(copy_.parameters(), self.models[0].parameters()):
                if theirs.grad is not None:
                    moved = theirs.grad.to(ours.device)
                    ours.grad = moved if ours.grad is None else ours.grad + moved
                    theirs.grad = None
        repas = [result[1] for result in results if result[1] is not None]
        return (sum(result[0] for result in results), sum(repas) if repas else None,
                sum(result[2] for result in results), None)


@torch.no_grad()
def caption_gap(model, optimizer, ema, source, cfg, device):
    """
    How much the caption matters: the loss on held-out photos when each is given
    another photo's caption, minus the loss with its own, at the same noise. Near
    zero means the model is ignoring the words; the larger it grows, the more the
    picture depends on the prompt. Returns None with fewer than two held-out photos.
    """
    batches = [batch for batch in source.validation_batches() if batch["latents"].shape[0] == 1]
    if len(batches) < 2:
        return None

    optimizer.push(ema.shadow)
    model.eval()
    generator = torch.Generator().manual_seed(4321)
    own = swapped = 0.0
    for index, batch in enumerate(batches):
        other = batches[(index + 1) % len(batches)]
        noisy, timestep, target = create_flow_batch(
            batch["latents"], model.token_pixels, model.patch_size,
            generator=generator, timestep=torch.full((1,), 0.35),      # noisy enough that layout is still open
        )
        for name, words in (("own", batch), ("swapped", other)):
            mask = words.get("text_mask")
            with autocast(cfg, device):
                prediction = model(
                    noisy.to(device), words["text"].to(device), timestep.to(device),
                    text_mask=None if mask is None else mask.to(device),
                    **model_inputs(batch, device),
                )
            loss = F.mse_loss(prediction.float(), target.to(device)).item()
            own, swapped = (own + loss, swapped) if name == "own" else (own, swapped + loss)
    model.train()
    optimizer.push()
    return (swapped - own) / len(batches)


@torch.no_grad()
def validate(model, optimizer, ema, source, cfg, device, batches=None):
    """
    Flow loss of the EMA weights on held-out images, fixed noise and timesteps. By default the QUICK check: every
    held-out photo, small. Given `batches`, those instead (the native-size check uses this with its own few).
    """
    batches = source.validation_batches() if batches is None else batches
    if not batches:
        return None

    optimizer.push(ema.shadow)
    model.eval()
    generator = torch.Generator().manual_seed(1234)

    total, count = 0.0, 0
    for batch in batches:
        for t in (0.2, 0.5, 0.8):
            size = batch["latents"].shape[0]
            noisy, timestep, target = create_flow_batch(
                batch["latents"], model.token_pixels, model.patch_size,
                generator=generator, timestep=torch.full((size,), t),
            )
            mask = batch.get("text_mask")
            with autocast(cfg, device):
                prediction = model(
                    noisy.to(device), batch["text"].to(device), timestep.to(device),
                    text_mask=None if mask is None else mask.to(device),
                    **model_inputs(batch, device),
                )
            total += F.mse_loss(prediction.float(), target.to(device)).item()
            count += 1

    model.train()
    optimizer.push()                    # back to the training weights
    return total / count


# ============================================================
# CHECKPOINTS
# ============================================================

def atomic_save(payload, path):
    temporary = Path(str(path) + ".tmp")
    try:
        torch.save(payload, temporary)
    except BaseException:
        temporary.unlink(missing_ok=True)   # half a file left behind would only use up the disk
        raise
    os.replace(temporary, path)         # a power cut never leaves half a file


def disk_plan(folder, parameters, keep, log=print):
    """
    How many checkpoints this machine's disk has room to keep (at most `keep`).
    A checkpoint holds the weights, their average and the optimizer: about 16 bytes
    a parameter. Fewer are kept here if the disk is small (R2 still keeps `keep`);
    if not even one fits beside the one being written, the run stops before it starts.
    """
    free = shutil.disk_usage(folder).free
    each, best = parameters * 16, parameters * 4
    fits = int((free - 2 * best) // each) - 1          # one more is being written while the others exist
    if fits < 1:
        raise SystemExit(f"This machine's disk is too small to save checkpoints: {free / 1e9:.0f} GB free, "
                         f"and each checkpoint is about {each / 1e9:.0f} GB. Start it again with a larger disk.")
    if fits < keep:
        log(f"Disk: {free / 1e9:.0f} GB free, so {fits} checkpoint(s) are kept on this machine instead of {keep}. "
            f"R2 still keeps {keep}.", flush=True)
    else:
        log(f"Disk: {free / 1e9:.0f} GB free, enough for checkpoints ({each / 1e9:.0f} GB each).", flush=True)
    return min(keep, fits)


def latest_checkpoint(folder):
    files = sorted(Path(folder).glob("step_*.pt"))
    return files[-1] if files else None


def save_checkpoint(folder, state, optimizer, ema, cfg, model, keep=None):
    path = Path(folder) / f"step_{state['step']:07d}.pt"
    atomic_save({
        **state,
        "fingerprint": architecture_fingerprint(model),
        "model_config": model.config,
        "model": optimizer.weights(),           # loads into ScotGen directly
        "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict(),
        "rng": torch.get_rng_state(),
        "config": asdict(cfg),
    }, path)

    for old in sorted(Path(folder).glob("step_*.pt"))[:-(keep or cfg.keep_checkpoints)]:
        old.unlink()
    return path


# ============================================================
# TRAINING
# ============================================================

def train(cfg, source, steps=None, resume=True, new_wave=False, wave_steps=None, inject_nan_at=None,
          external=True, diary=None):
    """
    Runs `steps` optimiser steps (default: to the end of the current wave).
    `resume` is True (latest checkpoint in run_dir), a checkpoint path, or False.
    `external=False` keeps the run off the dashboard and out of R2 (tests, measurements).
    `diary` draws sample pictures at intervals (scotgen/sample.py); "auto" builds one for a real run.
    Returns the per-step metrics.
    """
    if cfg.cpu_threads:
        torch.set_num_threads(cfg.cpu_threads)

    run_dir = Path(cfg.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    # Does nothing unless LAB_API_URL is set.
    reporter = Reporter.from_env() if external else Reporter()

    def log(record):
        with open(metrics_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        reporter.log(record)
    log.progress = reporter.progress                # the loop says what it is doing between steps (see Reporter.progress)

    device = get_device(cfg.device)
    model = build_model(cfg, device)
    optimizer = make_optimizer(model, cfg)
    ema = Ema(optimizer, cfg.ema_decay)
    fingerprint = architecture_fingerprint(model)

    # "wave_shape" is the current wave's [warm-up, full, winding-down] steps. It is kept in the
    # checkpoint so a wave that is continued on another machine keeps the length it began with.
    state = {"step": 0, "wave": 1, "wave_start": 0, "lr_scale": 1.0, "best_val": None, "wave_shape": None, "latent_transform": None, "batch_scale": 1.0, "batch_scale_for": None, "best_val_on": None, "earlier_bests": [], "saving_memory": False}

    # Copies checkpoints to R2 when it is configured; a fresh machine pulls the latest back.
    sync = CheckpointSync.from_env(run_dir.name, cfg.keep_checkpoints) if external else None
    if sync is not None:
        # The lab shows which step is safely in storage: that is what a stopped run resumes from.
        sync.on_progress = lambda sent: reporter.progress("saving", sent)
        sync.on_saved = lambda step: reporter._call("PATCH", f"/runs/{reporter.run_id}",
                                                    {"checkpoint_step": step}) if reporter.run_id else None

    checkpoint = resume if isinstance(resume, (str, Path)) else (
        latest_checkpoint(checkpoint_dir) if resume else None
    )
    if checkpoint is None and resume is True and sync is not None:
        checkpoint = sync.restore_latest(checkpoint_dir)
    if checkpoint is not None:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["fingerprint"] != fingerprint:
            raise RuntimeError(
                f"{checkpoint} was saved by a different model "
                f"({data['model_config']}); it cannot resume this one."
            )
        optimizer.load(data["model"], data["optimizer"])
        ema.load_state_dict(data["ema"])
        torch.set_rng_state(data["rng"])
        state = {key: data.get(key, default) for key, default in state.items()}     # older checkpoints lack newer keys
        del data
        print(f"Resumed from {checkpoint} (step {state['step']}, wave {state['wave']})", flush=True)

    # The units the model works in belong to the model, not to whichever dataset it is shown next. Latents are scaled
    # by a mean and spread measured over the photos prepared so far; every newly frozen dataset carries the figures
    # of that day. A run carried on with a later dataset used those newer figures, so the same photograph reached the
    # same weights as different numbers. The figures a run began with are now kept in its checkpoints and used for
    # as long as it goes on, and for drawing with it afterwards.
    if hasattr(source, "mean") and hasattr(source, "spread"):
        kept = state.get("latent_transform")
        if kept:
            mean = torch.tensor(kept["mean"], dtype=torch.float32).view(-1, 1, 1)
            spread = torch.tensor(kept["std"], dtype=torch.float32).view(-1, 1, 1)
            if mean.shape == source.mean.shape:
                moved = float((source.mean - mean).abs().max()), float((source.spread / spread - 1).abs().max())
                if max(moved) > 1e-6:
                    print(f"Keeping the latent units this run was trained in (from dataset v{kept.get('dataset')}), not the ones "
                          f"measured for dataset v{getattr(source, 'version', '?')}: the mean differs by up to {moved[0]:.4f} "
                          f"and the spread by up to {moved[1]:.1%}.", flush=True)
                source.mean, source.spread = mean, spread
        else:
            state["latent_transform"] = {"mean": source.mean.flatten().tolist(), "std": source.spread.flatten().tolist(),
                                         "dataset": getattr(source, "version", None), "formula": "(latent - mean) / std"}
            if checkpoint is not None:
                print("This run's checkpoints did not record the latent units it was trained in. They are taken from the "
                      f"dataset in hand (v{getattr(source, 'version', '?')}) from here on; whether an earlier dataset's were "
                      "used before cannot be told from the checkpoint.", flush=True)

    if new_wave:
        state["wave"] += 1
        state["wave_start"] = state["step"]
        state["wave_shape"] = None
    if state["wave_shape"] is None:                 # a wave that is just beginning takes the length asked for
        state["wave_shape"] = wave_shape(wave_steps) if wave_steps else [cfg.warmup_steps, cfg.stable_steps, cfg.decay_steps]
    elif wave_steps and sum(state["wave_shape"]) != wave_steps:
        print(f"This wave began as {sum(state['wave_shape']):,} steps and keeps that length; "
              f"a new length takes effect with the next wave.", flush=True)
    cfg.warmup_steps, cfg.stable_steps, cfg.decay_steps = state["wave_shape"]

    if steps is None:
        steps = max(cfg.wave_steps - (state["step"] - state["wave_start"]), 0)

    print(f"Model {model.config['version']} | fingerprint {fingerprint} | "
          f"{optimizer.parameter_count:,} parameters", flush=True)
    print(f"Device {device} | optimiser on {optimizer.location} | {cfg.precision} | "
          f"checkpointing {checkpointing_label(cfg)} | "
          f"batch budget {cfg.batch_tokens or 'one crop'}", flush=True)
    print(f"Wave {state['wave']} | REPA weight {repa_weight(cfg, state['wave'])} | "
          f"{steps} optimiser steps x {cfg.accumulation_steps} micro-batches", flush=True)

    # How far batches had to be cut to fit the card is remembered with the run, so a run that is carried on does not
    # start too big and run out of memory all over again. It is only kept where the conditions are the same: the same
    # card, the same batch budget, the same largest size. On anything else it starts from the full budget and adapts.
    fits = {"hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
            "batch_tokens": cfg.batch_tokens, "largest_view": cfg.largest_view}
    same_footing = state.get("batch_scale_for") == fits
    if state.get("batch_scale_for") != fits:
        if state.get("batch_scale", 1.0) != 1.0:
            print(f"Batches had been cut to {state['batch_scale']:.2f}x on a different card or with different settings; starting from the full budget here.", flush=True)
        state["batch_scale"], state["batch_scale_for"] = 1.0, fits
        # A card with more memory than the settings were written for (an H200 on the H100's settings) would otherwise
        # do an H100's work at an H200's price. Its extra room goes to bigger micro-batches from the first step; if
        # that proves too much, the cut for running out of memory below brings it back down.
        if device.type == "cuda" and cfg.card_gb and cfg.batch_tokens:
            gb = 1024 ** 3
            smallest = min(torch.cuda.get_device_properties(index).total_memory for index in range(max(1, cfg.cards))) / gb
            grown = min(room_scale(cfg.card_gb, smallest, torch.cuda.memory_allocated(device) / gb),
                        OWNER_SETTINGS["batch_tokens"][1] / cfg.batch_tokens)
            if grown > 1.0:
                state["batch_scale"] = grown
                print(f"This card has {smallest:.0f} GB and the settings were written for {cfg.card_gb} GB: batches start at "
                      f"{grown:.2f}x to use the room.", flush=True)
    elif state["batch_scale"] != 1.0:
        print(f"Carrying on with batches at {state['batch_scale']:.2f}x, as they were cut to fit this card before.", flush=True)

    # The memory saving, turned off for this run to make steps quicker. Whether this card had the room is remembered
    # with the run in the same way: found too small before, on this card with these settings, it starts with it on.
    if cfg.checkpoint_fallback:
        if state.get("saving_memory") and same_footing:
            cfg.gradient_checkpointing = True
            model.enable_gradient_checkpointing(True)
            print("The memory saving is on: this card ran out of memory without it before.", flush=True)
        else:
            state["saving_memory"] = False
            print("The memory saving is off for this run, so steps should be quicker. If the card runs out of memory "
                  "it turns itself back on and carries on.", flush=True)
    else:
        state["saving_memory"] = False

    # A run that saves nothing (the memorising test) needs no room for checkpoints.
    state["local_keep"] = disk_plan(checkpoint_dir, optimizer.parameter_count, cfg.keep_checkpoints) if cfg.save else 0
    target_step = state["step"] + steps
    reporter.start_run(
        run_dir.name,
        model_version=model.config["version"], fingerprint=fingerprint,
        parameters=optimizer.parameter_count,
        hardware=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        # What the trainer is ACTUALLY using, after the profile, the stage, the owner's changes and the resumed state
        # have all been applied: not what the form said, but what is true here. `effective` is the short answer to
        # "what settings were really used for this stretch of training?".
        profile={**asdict(cfg), "effective": {
            "stage": getattr(cfg, "stage", None), "recipe": getattr(cfg, "recipe", None),
            "changed_by_owner": sorted(getattr(cfg, "changed", []) or []),
            "resumed_from_step": state["step"], "wave": state["wave"], "wave_shape": state["wave_shape"],
            "base_learning_rate": cfg.lr,
            "learning_rate_now": learning_rate(cfg, state["step"] + 1 - state["wave_start"]) * state["lr_scale"],
            "batch_scale": state["batch_scale"], "largest_view": cfg.largest_view,
            "sizes_in_use": sorted(getattr(cfg, "crop_mix", {}) or {}),
            "latent_units_from_dataset": (state.get("latent_transform") or {}).get("dataset")}},
        target_step=target_step,                    # where this session stops, for the time-left line
    )
    if diary == "auto":
        from scotgen.sample import make_diary
        diary = make_diary(cfg, source, reporter, run_dir.name)

    history = []
    failures = 0
    try:
        _training_loop(cfg, source, model, optimizer, ema, state, device, target_step,
                       checkpoint_dir, fingerprint, log, history, inject_nan_at, sync, diary)
    except BaseException:
        if sync is not None:
            sync.close()
        reporter.close("failed")
        raise
    if sync is not None:
        sync.close()
        # Finished training is not the same as safely saved. The last checkpoint is made sure of before the card goes,
        # and if storage still does not hold it the lab is told so in plain terms, with the step that IS safe.
        newest = sorted(checkpoint_dir.glob("step_*.pt"))
        if cfg.save and newest and not sync.ensure(newest[-1]):
            step = int(newest[-1].stem.split("_")[-1])
            print(f"NOT SAVED: step {step} did not reach storage ({sync.problems.get(newest[-1].name, 'no reason given')}). "
                  "The newest checkpoint in storage is an earlier one.", flush=True)
            if reporter.run_id:
                try:
                    reporter._call("PATCH", f"/runs/{reporter.run_id}", {"unsaved_step": step})
                except Exception:
                    pass
    reporter.close("finished" if state["step"] - state["wave_start"] >= cfg.wave_steps
                   else "stopped")
    return history


def _training_loop(cfg, source, model, optimizer, ema, state, device, target_step,
                   checkpoint_dir, fingerprint, log, history, inject_nan_at, sync=None, diary=None):
    failures = 0
    progress = getattr(log, "progress", lambda phase, value=None: None)
    cards = Cards(model, cfg, device)
    while state["step"] < target_step:
        step = state["step"] + 1
        lr = learning_rate(cfg, step - state["wave_start"]) * state["lr_scale"]
        repa_w = repa_weight(cfg, state["wave"])

        start = time.perf_counter()
        optimizer.zero_grad()

        flow_total = repa_total = None
        samples = 0
        failure = None

        if (cfg.small_first_steps or cfg.largest_view) and hasattr(source, "set_mix"):
            source.set_mix(view_mix(cfg, step))
        # How many micro-batches this update gathers: the usual number, or more when photos_per_step asks for it.
        # The count is settled before the first one, from how many photos a micro-batch has been holding lately,
        # because each one's loss is divided by it.
        micros = cfg.accumulation_steps
        if cfg.photos_per_step:
            usual = state.get("photos_per_micro") or 1.0
            micros = min(cfg.accumulation_steps * 8, max(micros, math.ceil(cfg.photos_per_step / usual)))

        if len(cards) > 1:
            # Several cards: the micro-batches are drawn first, then worked through on all the cards at once.
            batches = [source.train_batch(int(cfg.batch_tokens * state.get("batch_scale", 1.0))) for _ in range(micros)]
            flow_sum, repa_sum, samples, failure = cards.gather(batches, source, cfg, repa_w)
            if failure is None:
                flow_total = torch.tensor(flow_sum)
                repa_total = None if repa_sum is None else torch.tensor(repa_sum)
            elif failure == "out of memory":
                del batches
            batch = None

        for micro in range(micros if len(cards) == 1 else 0):
            micro_start = time.perf_counter()
            batch = source.train_batch(int(cfg.batch_tokens * state.get("batch_scale", 1.0)))
            try:
                loss, flow, repa = micro_step(model, batch, source, cfg, device, repa_w)

                value = loss.item()                     # the only sync per micro-step
                if inject_nan_at == (step, micro):
                    inject_nan_at, value = None, float("nan")
                if not math.isfinite(value):
                    failure = "non-finite loss"
                    break

                (loss / micros).backward()
            except torch.OutOfMemoryError:
                # One batch too big for the card must not end a paid run. This update is
                # dropped whole (a half-finished backward pass cannot be trusted), the
                # memory is handed back, and batches are made smaller from here on.
                loss = flow = repa = None
                failure = "out of memory"
                break
            if cfg.rest_ratio:
                time.sleep(cfg.rest_ratio * (time.perf_counter() - micro_start))

            samples += batch["latents"].shape[0]
            flow_total = flow if flow_total is None else flow_total + flow
            if repa is not None:
                repa_total = repa if repa_total is None else repa_total + repa

        micro_seconds = time.perf_counter() - start
        if failure is None and samples:
            state["photos_per_micro"] = 0.8 * (state.get("photos_per_micro") or samples / micros) + 0.2 * samples / micros

        if failure is None:
            gradient_norm, timings = optimizer.step(lr, cfg.max_grad_norm)
            if not math.isfinite(gradient_norm):
                failure = "non-finite gradients"

        if failure is not None:
            # Weights were never touched, so the last healthy state is intact.
            optimizer.zero_grad()
            failures += 1
            if failure == "out of memory":
                del batch
                torch.cuda.empty_cache()
                if cfg.checkpoint_fallback and not state.get("saving_memory"):
                    # The memory saving was turned off for speed and the card has not the room after all. It goes back
                    # on, for good, before any batch is made smaller: the run is then exactly as it was without the change.
                    state["saving_memory"] = True
                    cfg.gradient_checkpointing = True
                    for one in cards.models:
                        one.enable_gradient_checkpointing(True)
                    log({"event": "skipped_update", "step": step, "reason": "out of memory; memory saving turned back on",
                         "lr_scale": state["lr_scale"]})
                    print(f"Step {step}: the card ran out of memory with the memory saving off. It is back on from here; "
                          f"batches stay the size they were. ({failures}/{cfg.max_consecutive_failures})", flush=True)
                    if failures >= cfg.max_consecutive_failures:
                        raise RuntimeError("Training stopped: the card keeps running out of memory.")
                    continue
                state["batch_scale"] = state.get("batch_scale", 1.0) * 0.8
                shape = f"batches cut to {state['batch_scale']:.2f}x"
                log({"event": "skipped_update", "step": step, "reason": f"out of memory; {shape}",
                     "lr_scale": state["lr_scale"]})
                print(f"Step {step}: the card ran out of memory. Update skipped, {shape} "
                      f"({failures}/{cfg.max_consecutive_failures})", flush=True)
                if failures >= cfg.max_consecutive_failures:
                    raise RuntimeError("Training stopped: the card keeps running out of memory.")
                continue
            state["lr_scale"] *= cfg.nan_lr_cut
            log({"event": "skipped_update", "step": step, "reason": failure,
                 "lr_scale": state["lr_scale"]})
            print(f"Step {step}: {failure}. Update skipped, learning rate cut to "
                  f"{state['lr_scale']:.2f}x ({failures}/{cfg.max_consecutive_failures})",
                  flush=True)
            if failures >= cfg.max_consecutive_failures:
                raise RuntimeError("Training stopped: repeated non-finite updates.")
            continue

        failures = 0
        ema.update(optimizer)
        state["step"] = step

        record = {
            "step": step,
            "wave": state["wave"],
            "flow_loss": flow_total.item() / micros,
            "repa_loss": None if repa_total is None
            else repa_total.item() / micros,
            "grad_norm": gradient_norm,
            "lr": lr,
            "samples": samples,
            "micro_steps_s": micro_seconds,
            **timings,
            "step_s": time.perf_counter() - start,
        }

        if cfg.validate_every and step % cfg.validate_every == 0:
            progress("validation", step)
            value = validate(model, optimizer, ema, source, cfg, device)
            gap = caption_gap(model, optimizer, ema, source, cfg, device)
            if gap is not None:
                record["caption_gap"] = gap          # how much the prompt matters; see caption_gap()
            # A "best" belongs to what it was measured on. If the held-out photos, the latent units or the way they are
            # shown have changed since the best was set, the old figure is not a rival for the new one: it is put aside
            # with its own name, and a new series begins. More photos to TRAIN on does not change it.
            measured_on = source.validation_identity("quick") if hasattr(source, "validation_identity") else None
            if value is not None and measured_on != state.get("best_val_on"):
                if state.get("best_val") is not None and state.get("best_val_on") is not None:
                    state["earlier_bests"] = [*(state.get("earlier_bests") or []), {"on": state["best_val_on"], "best": state["best_val"], "until_step": step}][-20:]
                    state["best_val"] = None
                    print(f"Step {step}: the held-out check is not the one the earlier best was measured on, so a new best is kept from here.", flush=True)
                state["best_val_on"] = measured_on
            record["val_on"] = measured_on
            if value is not None:
                record["val_loss"] = value
                if state["best_val"] is None or value < state["best_val"]:
                    state["best_val"] = value
                    try:
                        atomic_save({"model": ema.shadow, "step": step, "val_loss": value,
                                     "fingerprint": fingerprint, "model_config": model.config,
                                     # What is needed to draw with it, and to know what it was the best OF.
                                     "config": asdict(cfg), "latent_transform": state.get("latent_transform"),
                                     "selected_by": "quick validation loss", "measured_on": measured_on},
                                    checkpoint_dir / "best_ema.pt")
                    except (OSError, RuntimeError) as error:
                        # The best average is a convenience; the full checkpoints hold it too. Training goes on.
                        print(f"Could not save best_ema.pt ({str(error).splitlines()[0]}). Training continues.", flush=True)
                    else:
                        if sync is not None:
                            sync.push(checkpoint_dir / "best_ema.pt", rolling=False)

        # The check at the stage's own full size: a few held-out photos, far less often than the quick one. It is
        # recorded under its own name and never passed off as the quick figure, and it does not choose "best": what
        # it is for is seeing whether detail at full size is improving. Where no held-out photo is big enough, it is
        # said once, not shown as a pass.
        if getattr(cfg, "native_validate_every", 0) and step % cfg.native_validate_every == 0 and hasattr(source, "native_validation_batches"):
            progress("validation", step)
            started = time.perf_counter()
            native, chosen = source.native_validation_batches()
            if native:
                record["val_native_loss"] = validate(model, optimizer, ema, source, cfg, device, batches=native)
                record["val_native_on"] = source.validation_identity("native", chosen["views"])
                record["val_native_photos"] = len(native)
                record["val_native_s"] = time.perf_counter() - started
            elif not state.get("native_missing_said"):
                state["native_missing_said"] = True
                print("No held-out photo is big enough to check at this stage's full size, so there is no full-size figure. "
                      "The quick check goes on as before.", flush=True)

        if cfg.save and (step % cfg.checkpoint_every == 0 or step == target_step):
            progress("saving", step)
            started = time.perf_counter()
            try:
                saved = save_checkpoint(checkpoint_dir, state, optimizer, ema, cfg, model, keep=state.get("local_keep"))
            except (OSError, RuntimeError) as error:
                # Most likely a full disk: make room by dropping all but the newest checkpoint here, and try once more.
                print(f"Could not save the checkpoint ({str(error).splitlines()[0]}). Making room and trying again.", flush=True)
                for old in sorted(checkpoint_dir.glob("step_*.pt"))[:-1]:
                    old.unlink(missing_ok=True)
                state["local_keep"] = 1
                saved = save_checkpoint(checkpoint_dir, state, optimizer, ema, cfg, model, keep=1)
            record["checkpoint_s"] = time.perf_counter() - started
            if sync is not None:
                sync.push(saved)

        if diary is not None and diary.due(step, target_step):
            progress("drawing", step)
            started = time.perf_counter()
            diary.draw(model, optimizer, ema, cfg, device, step, state["wave"],
                       autocast=lambda: autocast(cfg, device), null_text=source.null_text, last_step=target_step)
            record["diary_s"] = time.perf_counter() - started

        log(record)
        history.append(record)
        if cfg.stop_at_fall and len(history) >= 40:
            began = sum(one["flow_loss"] for one in history[:10]) / 10
            lately = sum(one["flow_loss"] for one in history[-10:]) / 10
            if lately <= cfg.stop_at_fall * began:
                print(f"Step {step}: the loss is at {lately / began:.0%} of where it began. Stopping there.", flush=True)
                if diary is not None and getattr(diary, "at_stop", False):
                    diary.draw(model, optimizer, ema, cfg, device, step, state["wave"],
                               autocast=lambda: autocast(cfg, device), null_text=source.null_text, last_step=step)
                break

        repa_text = "" if record["repa_loss"] is None else f" | repa {record['repa_loss']:.4f}"
        val_text = f" | val {record['val_loss']:.4f}" if "val_loss" in record else ""
        if "caption_gap" in record:
            val_text += f" | words {record['caption_gap']:+.4f}"
        print(f"Step {step} | flow {record['flow_loss']:.4f}{repa_text}{val_text} | "
              f"grad {gradient_norm:.3f} | lr {lr:.2e} | {samples} samples | "
              f"{record['step_s']:.1f}s", flush=True)


# ============================================================
# THE MEMORISING TEST
# ============================================================

class Recall:
    """
    The memorising test's proof you can look at. When it stops, a few of the photos it was taught are drawn from
    their captions alone, starting from noise, and stored beside the photos themselves. If it has learnt them, each
    pair looks like the same picture. Has the trainer's diary interface; never raises.
    """
    at_stop = True
    MOST = 4

    def __init__(self, source, tier, log=print):
        self.source, self.tier, self.log, self.pairs, self.note = source, tier, log, [], None

    def due(self, step, last_step):
        return step == last_step

    def draw(self, model, optimizer, ema, cfg, device, step, wave, autocast=None, null_text=None, last_step=None):
        if self.pairs or self.note:
            return
        was_training = model.training
        try:
            from scotgen.codec_test import KVAECodec
            from scotgen.prepare import CODEC_MODEL
            from scotgen.sample import decode_in_tiles, draw_latent, to_jpeg
            from scotgen.storage import r2_client
            source = self.source
            members = (getattr(source, "members", None) or {}).get((self.tier, "whole")) or []
            client, bucket = r2_client(), os.environ.get("R2_BUCKET_MEDIA")
            if not members:
                self.note = "None of these photos is used whole at this size, so there was no whole picture to draw."
            elif client is None or not bucket:
                self.note = "Storage is not connected, so the pictures could not be kept."
            if self.note:
                self.log(f"Recall: {self.note}")
                return
            model.eval()
            drawn = []
            for index in members[:self.MOST]:
                photo = source.training[index]
                scale, rows, columns = source.view_for(photo, source.budgets[self.tier], "whole")
                text = source.part(photo, photo.get("text", "text"))["text"].float().unsqueeze(0)
                # Guidance of 1 is the caption alone: this model was never shown an empty caption to steer against.
                latent = draw_latent(model, text, null_text, rows, columns, seed=7 + index, device=device,
                                     guidance=1.0, scale=float(scale), autocast=autocast)
                drawn.append((photo, scale, latent))
            model.train(was_training)
            codec = KVAECodec(CODEC_MODEL, os.environ.get("KVAE_CODE", "/workspace/kvae"), device)
            prefix = os.environ.get("R2_PREFIX", "scotgen").strip("/")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            try:
                for photo, scale, latent in drawn:
                    made = decode_in_tiles(codec.decode, latent * source.spread + source.mean)
                    real = decode_in_tiles(codec.decode, source.part(photo, f"s{scale}")["latent"].float().unsqueeze(0))
                    pair = {"photo_id": photo["id"]}
                    for name, pixels in (("photo", real), ("drawn", made)):
                        key = f"{prefix}/tests/memorise/{stamp}/{photo['id']}_{name}.jpg"
                        client.put_object(Bucket=bucket, Key=key, Body=to_jpeg(pixels, quality=95), ContentType="image/jpeg")
                        pair[name] = {"bucket": "media", "key": key}
                    self.pairs.append(pair)
            finally:
                del codec
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.log(f"Recall: drew {len(self.pairs)} of the photos from their captions, to set beside the photos themselves.")
        except Exception as error:
            self.note = f"The pictures could not be drawn ({type(error).__name__}: {error})."[:300]
            self.log(f"Recall: {self.note}")
        finally:
            model.train(was_training)


MEMORISE_PASS = 0.25            # learnt by heart. Half is not enough: a model that has only learnt to remove noise, and nothing of the photos, gets to about half. The test stops here.
MEMORISE_SLOW = 0.9             # not even a tenth off after every step allowed: it is not learning


def memorise(cfg, source, photos=16, steps=1500, log=print):
    """
    Can this model, on this card, with these settings, learn at all? It is shown the same few photos over and
    over, with nothing held back and nothing made harder, which any working trainer learns by heart. It stops as
    soon as the loss is down to a quarter of where it began. If the loss has barely moved after every step allowed, something is broken and
    a real wave would be money spent on nothing. Nothing is saved. Returns the report that goes to the studio.
    """
    import copy
    cfg = copy.deepcopy(cfg)
    # The smallest size the photos can actually be shown at: a dataset frozen before the 512 px size has none of it.
    usable = [name for name in getattr(source, "tier_names", cfg.crop_mix) if name in cfg.crop_tiers] or list(cfg.crop_mix)
    smallest = min(usable, key=lambda name: cfg.crop_tiers[name])
    cfg.crop_mix = {name: (1.0 if name == smallest else 0.0) for name in cfg.crop_mix}
    cfg.largest_view = 0
    if hasattr(source, "set_mix"):
        source.set_mix(cfg.crop_mix)
    cfg.caption_dropout, cfg.short_caption_share, cfg.reference_share = 0.0, 0.0, 0.0
    cfg.small_first_steps, cfg.photos_per_step = 0, 0
    cfg.warmup_steps, cfg.stable_steps, cfg.decay_steps = min(20, steps // 4), steps, 0
    cfg.validate_every, cfg.sample_every, cfg.save, cfg.rest_ratio = 0, 0, False, 0.0
    cfg.stop_at_fall = MEMORISE_PASS
    # Each update sees about all of the photos once.
    held = max(1, int(source.train_batch(cfg.batch_tokens)["latents"].shape[0]))
    cfg.accumulation_steps = max(1, math.ceil(photos / held))
    began = time.time()
    recall = Recall(source, smallest, log) if hasattr(source, "view_for") and hasattr(source, "part") else None
    with tempfile.TemporaryDirectory() as folder:
        cfg.run_dir = folder
        history = train(cfg, source, steps=steps, resume=False, external=False, diary=recall)
    losses = [record["flow_loss"] for record in history]
    if len(losses) < 20:
        raise SystemExit("The memorising test stopped before it had enough steps to judge.")
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    fell_to = last / max(first, 1e-9)
    verdict = "learns" if fell_to <= MEMORISE_PASS else "stuck" if fell_to > MEMORISE_SLOW else "slow"
    size = max(1, len(losses) // 60)
    device = get_device(cfg.device)
    report = {
        "kind": "memorise", "photos": photos, "steps": len(losses), "most_steps": steps,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "model": {"kwargs": cfg.model_kwargs},
        "start_loss": round(first, 4), "end_loss": round(last, 4), "fell_to": round(fell_to, 3),
        "verdict": verdict, "passed": verdict == "learns",
        "seconds_per_step": round(sum(record["step_s"] for record in history) / len(history), 2),
        "photos_per_step": round(sum(record["samples"] for record in history) / len(history), 1),
        "minutes": round((time.time() - began) / 60, 1),
        "curve": [{"x": chunk[-1]["step"], "y": round(sum(r["flow_loss"] for r in chunk) / len(chunk), 4)}
                  for chunk in (history[at:at + size] for at in range(0, len(history), size))],
    }
    if recall is not None:
        report["pictures"], report["pictures_note"] = recall.pairs, recall.note
    log(f"\nMemorising test: loss {first:.3f} -> {last:.3f} in {len(losses)} steps ({fell_to:.0%} of where it began). "
        + {"learns": "PASSED: it learns.",
           "slow": "It is learning, but had not halved the loss in the steps allowed.",
           "stuck": "FAILED: the loss has barely moved. Do not start a wave until this passes."}[verdict])
    return report


# ============================================================
# TESTS
# ============================================================

def test_adamw_agreement():
    """Both optimiser modes must match torch AdamW + clip_grad_norm_."""
    torch.manual_seed(42)
    cfg = TrainConfig()

    def build():
        return nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8))

    reference, offloaded, on_device = build(), build(), build()
    offloaded.load_state_dict(reference.state_dict())
    on_device.load_state_dict(reference.state_dict())

    ordinary = torch.optim.AdamW(
        parameter_groups(reference.named_parameters(), cfg.weight_decay),
        lr=cfg.lr, betas=cfg.betas, eps=cfg.eps,
    )
    candidates = {"cpu-offloaded": (offloaded, CPUOffloadedAdamW(offloaded, cfg)),
                  "on-device": (on_device, GpuAdamW(on_device, cfg))}

    inputs, targets = torch.randn(4, 16), torch.randn(4, 8) * 50   # large: clipping is active

    for step in range(1, 4):
        ordinary.zero_grad(set_to_none=True)
        F.mse_loss(reference(inputs), targets).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), cfg.max_grad_norm)
        ordinary.step()

        for label, (network, optimizer) in candidates.items():
            optimizer.zero_grad()
            F.mse_loss(network(inputs), targets).backward()
            norm, _ = optimizer.step(cfg.lr, cfg.max_grad_norm)
            difference = max(
                (a - b).abs().max().item()
                for a, b in zip(reference.parameters(), network.parameters())
            )
            print(f"Step {step} {label:<14} gradient norm {norm:.2f} | "
                  f"max weight difference {difference:.2e}")
            assert norm > cfg.max_grad_norm and difference < 1e-7

    print("ADAMW AGREEMENT PASSED")


def self_test():
    """Falling loss, exact resume, NaN recovery, both optimiser modes, batches, bf16."""
    # Small views first: the mix starts on the two smallest sizes and ends on the profile's own.
    leaning = TrainConfig(small_first_steps=100)
    first, middle, after = view_mix(leaning, 1), view_mix(leaning, 51), view_mix(leaning, 101)
    assert first["M"] == first["L"] == 0 and abs(sum(first.values()) - 1) < 1e-9 and first["XS"] > leaning.crop_mix["XS"]
    assert 0 < middle["L"] < leaning.crop_mix["L"] and after == leaning.crop_mix
    assert view_mix(TrainConfig(), 1) == TrainConfig().crop_mix
    # A largest size leaves out everything above it. A size the profile gives no share of its own is used alone.
    capped = TrainConfig(crop_tiers={"XXS": 32, "XS": 64, "S": 128}, crop_mix={"XXS": 0.0, "XS": 0.5, "S": 0.5}, largest_view=512)
    assert view_mix(capped, 1) == view_mix(capped, 9999) == {"XXS": 1.0, "XS": 0.0, "S": 0.0}
    capped.largest_view = 1024
    assert view_mix(capped, 1) == {"XXS": 0.0, "XS": 0.5, "S": 0.0}
    print("SMALL VIEWS FIRST PASSED", flush=True)

    # Several cards (the processor stands in for them here): what two copies find between them is what one finds
    # alone, to within rounding, and a run on two learns as a run on one does.
    def one_update(count):
        torch.manual_seed(7)
        net = ScotGen(**TINY)
        for parameter in net.parameters():                  # zero-initialised layers pass no gradient back: wake them
            if float(parameter.abs().sum()) == 0:
                torch.nn.init.normal_(parameter, std=0.02)
        setup = TrainConfig(device="cpu", cards=count, gradient_checkpointing=False, attention_chunk_train=0,
                            caption_dropout=0.0, model_kwargs=dict(TINY), crop_tiers={"S": 16}, crop_mix={"S": 1.0})
        feed = make_synthetic_source(setup, text_length=8)
        torch.manual_seed(11)
        batches = [feed.train_batch(256) for _ in range(4)]
        several = Cards(net, setup, torch.device("cpu"), log=lambda text: None)
        original = torch.Generator.manual_seed
        # The same noise for the same micro-batch, whichever copy works on it and in whatever order.
        lock, seeds = __import__("threading").Lock(), {id(batch["latents"]): 100 + number for number, batch in enumerate(batches)}
        real = globals()["create_flow_batch"]
        def seeded(latents, *rest):
            with lock:
                torch.manual_seed(seeds[id(latents)])
                return real(latents, *rest)
        globals()["create_flow_batch"] = seeded
        try:
            flow, _, photos, failure = several.gather(batches, feed, setup, 0.0)
        finally:
            globals()["create_flow_batch"] = real
        assert failure is None and photos == sum(batch["latents"].shape[0] for batch in batches)
        return flow, torch.cat([parameter.grad.flatten() for parameter in net.parameters() if parameter.grad is not None])
    flow_one, grad_one = one_update(1)
    flow_two, grad_two = one_update(2)
    assert abs(flow_one - flow_two) < 1e-4 and grad_one.shape == grad_two.shape, (flow_one, flow_two)
    assert float((grad_one - grad_two).abs().max()) < 1e-5 * max(1.0, float(grad_one.abs().max())), float((grad_one - grad_two).abs().max())
    print("SEVERAL CARDS PASSED", flush=True)

    tiny = dict(TINY)
    folder = Path(tempfile.mkdtemp())

    def config(name, **overrides):
        values = dict(device="cpu", accumulation_steps=2, warmup_steps=2, stable_steps=500,
                      checkpoint_every=3, validate_every=3, model_kwargs=tiny,
                      crop_tiers={"S": 16}, crop_mix={"S": 1.0},
                      run_dir=str(folder / name))
        return TrainConfig(**{**values, **overrides})

    def source(**extra):
        return SyntheticSource(text_dim=128, repa_dim=128, **extra)

    try:
        # 1. Kill and resume: steps 4-6 must repeat exactly.
        torch.manual_seed(0)
        first = train(config("a"), source(), steps=6, external=False)
        checkpoint = folder / "a" / "checkpoints" / "step_0000003.pt"
        resumed = train(config("b"), source(), steps=3, resume=checkpoint, external=False)
        gap = max(abs(x["flow_loss"] - y["flow_loss"]) for x, y in zip(first[3:], resumed))
        assert [r["step"] for r in resumed] == [4, 5, 6] and gap < 1e-6, gap
        assert "val_loss" in first[2] and (folder / "a" / "checkpoints" / "best_ema.pt").exists()
        print(f"\nRESUME PASSED (loss gap after resume {gap:.1e})\n")

        # 1a. The units a run was trained in are kept with it. Carried on with a dataset whose figures have moved
        # (more photos were measured since), it still works in its own, and its checkpoints say which those are.
        def measured(mean, spread):
            made = source()
            made.mean, made.spread, made.version = torch.full((4, 1, 1), mean), torch.full((4, 1, 1), spread), 1
            return made
        train(config("units"), measured(10.0, 2.0), steps=3, external=False)
        kept = folder / "units" / "checkpoints" / "step_0000003.pt"
        saved = torch.load(kept, map_location="cpu", weights_only=True)
        assert saved["latent_transform"]["mean"] == [10.0] * 4 and saved["latent_transform"]["std"] == [2.0] * 4
        later = measured(10.5, 2.6)                                             # a newer dataset's figures
        train(config("units-on"), later, steps=1, resume=kept, external=False)
        assert later.mean.flatten().tolist() == [10.0] * 4 and later.spread.flatten().tolist() == [2.0] * 4
        best = torch.load(folder / "units" / "checkpoints" / "best_ema.pt", map_location="cpu", weights_only=True)
        assert best["latent_transform"] == saved["latent_transform"] and best["selected_by"] == "quick validation loss" and "config" in best
        print("LATENT UNITS KEPT ACROSS DATASETS PASSED\n")

        # 1aa. How far batches were cut to fit the card is kept with the run, and used again only on the same footing.
        cut = torch.load(kept, map_location="cpu", weights_only=True)
        assert cut["batch_scale"] == 1.0 and cut["batch_scale_for"]["batch_tokens"] == 0
        cut["batch_scale"] = 0.64                                                # as if memory had run out twice
        torch.save(cut, folder / "cut.pt")
        train(config("cut-same"), measured(10.0, 2.0), steps=1, resume=folder / "cut.pt", external=False)
        after = torch.load(sorted((folder / "cut-same" / "checkpoints").glob("step_*.pt"))[-1], map_location="cpu", weights_only=True) \
            if list((folder / "cut-same" / "checkpoints").glob("step_*.pt")) else None
        same = train(config("cut-same2", checkpoint_every=1), measured(10.0, 2.0), steps=1, resume=folder / "cut.pt", external=False)
        kept_scale = torch.load(sorted((folder / "cut-same2" / "checkpoints").glob("step_*.pt"))[-1], map_location="cpu", weights_only=True)
        assert kept_scale["batch_scale"] == 0.64                                 # the same card and settings: carried on as cut
        train(config("cut-other", checkpoint_every=1, largest_view=512), measured(10.0, 2.0), steps=1, resume=folder / "cut.pt", external=False)
        other = torch.load(sorted((folder / "cut-other" / "checkpoints").glob("step_*.pt"))[-1], map_location="cpu", weights_only=True)
        assert other["batch_scale"] == 1.0 and other["batch_scale_for"]["largest_view"] == 512      # different settings: from the full budget
        print("BATCH CUT RESTORED ON THE SAME FOOTING PASSED\n")

        # 1ab. A "best" belongs to what it was measured on. Carried on with different held-out photos (or units, or
        # views), the earlier best is put aside under its own name and a new one is kept; it is not beaten or defended
        # by a figure measured on something else.
        def held_out(name):
            made = measured(10.0, 2.0)
            made.validation_identity = lambda kind="quick", views=None: f"{name}-{kind}"
            return made
        train(config("best-a"), held_out("cohort-a"), steps=3, external=False)
        first_best = torch.load(folder / "best-a" / "checkpoints" / "step_0000003.pt", map_location="cpu", weights_only=True)
        assert first_best["best_val_on"] == "cohort-a-quick" and first_best["best_val"] is not None and first_best["earlier_bests"] == []
        saved_best = torch.load(folder / "best-a" / "checkpoints" / "best_ema.pt", map_location="cpu", weights_only=True)
        assert saved_best["measured_on"] == "cohort-a-quick"
        train(config("best-b"), held_out("cohort-b"), steps=3, resume=folder / "best-a" / "checkpoints" / "step_0000003.pt", external=False)
        second = torch.load(folder / "best-b" / "checkpoints" / "step_0000006.pt", map_location="cpu", weights_only=True)
        assert second["best_val_on"] == "cohort-b-quick" and second["earlier_bests"] == [{"on": "cohort-a-quick", "best": first_best["best_val"], "until_step": 6}]
        # Carried on with the same held-out check, the best simply carries on.
        train(config("best-a2"), held_out("cohort-a"), steps=3, resume=folder / "best-a" / "checkpoints" / "step_0000003.pt", external=False)
        same = torch.load(folder / "best-a2" / "checkpoints" / "step_0000006.pt", map_location="cpu", weights_only=True)
        assert same["best_val_on"] == "cohort-a-quick" and same["earlier_bests"] == [] and same["best_val"] <= first_best["best_val"]
        print("BEST BELONGS TO WHAT IT WAS MEASURED ON PASSED\n")

        # 1b. Wave length: chosen when a wave begins, kept when that wave is continued, new with a new wave.
        long = train(config("w"), source(), steps=3, wave_steps=3000, external=False)
        saved = torch.load(folder / "w" / "checkpoints" / "step_0000003.pt", map_location="cpu", weights_only=False)
        assert saved["wave_shape"] == [100, 2400, 500] and abs(long[0]["lr"] - config("w").lr / 100) < 1e-12, long[0]["lr"]
        cfg = config("w")
        train(cfg, source(), steps=1, wave_steps=1500, external=False)                   # a continued wave keeps its length
        assert (cfg.warmup_steps, cfg.stable_steps, cfg.decay_steps) == (100, 2400, 500)
        cfg = config("w")
        train(cfg, source(), steps=1, new_wave=True, wave_steps=6000, external=False)    # a new wave takes the new one
        assert (cfg.warmup_steps, cfg.stable_steps, cfg.decay_steps) == (200, 4800, 1000)
        old = train(config("a"), source(), steps=1, external=False)                      # a checkpoint from before this existed
        assert old[0]["step"] == 7
        print("WAVE LENGTH PASSED\n")

        # 2. The same checkpoint continues in on-GPU optimiser mode.
        moved = train(config("c", optimizer_device="gpu", gradient_checkpointing=False,
                             attention_chunk_train=0), source(), steps=3, resume=checkpoint,
                      external=False)
        gap = max(abs(x["flow_loss"] - y["flow_loss"]) for x, y in zip(first[3:], moved))
        assert gap < 1e-3, gap
        print(f"\nCHECKPOINT MOVES BETWEEN MODES PASSED (loss gap {gap:.1e})\n")

        # 3. Injected NaN: update skipped, learning rate cut, run continues.
        torch.manual_seed(0)
        cfg = config("d")
        recovered = train(cfg, source(), steps=3, inject_nan_at=(2, 1), external=False)
        events = [json.loads(line) for line in open(folder / "d" / "metrics.jsonl")]
        skipped = [e for e in events if e.get("event") == "skipped_update"]
        assert len(recovered) == 3 and len(skipped) == 1
        assert abs(skipped[0]["lr_scale"] - cfg.nan_lr_cut) < 1e-9
        print("\nNAN RECOVERY PASSED\n")

        # 3b. A batch too big for the card: update skipped, batches made smaller, run continues.
        torch.manual_seed(0)
        real_micro_step, calls = micro_step, [0]

        def tight(*arguments):
            calls[0] += 1
            if calls[0] == 2:
                raise torch.OutOfMemoryError("pretend the card is full")
            return real_micro_step(*arguments)

        globals()["micro_step"] = tight
        try:
            survived = train(config("d2"), source(), steps=3, external=False)
        finally:
            globals()["micro_step"] = real_micro_step
        events = [json.loads(line) for line in open(folder / "d2" / "metrics.jsonl")]
        skipped = [e for e in events if e.get("event") == "skipped_update"]
        assert len(survived) == 3 and len(skipped) == 1 and "out of memory" in skipped[0]["reason"]
        assert skipped[0]["lr_scale"] == 1.0                    # the learning rate is left alone
        print("\nOUT OF MEMORY RECOVERY PASSED\n")

        # 3b. The memory saving turned off for a run, on a card that turns out not to have the room: it goes back on,
        # for good, and the batches are left the size they were. Carried on on the same card, it starts with it on.
        speedy = apply_settings(config("d3", gradient_checkpointing=True, checkpoint_every=1), ["gradient_checkpointing=0"])
        assert speedy.gradient_checkpointing is False and speedy.checkpoint_fallback is True
        assert apply_settings(config("d3x", gradient_checkpointing=False), ["gradient_checkpointing=0"]).checkpoint_fallback is False
        assert apply_settings(config("d3y", gradient_checkpointing=False), ["gradient_checkpointing=1"]).gradient_checkpointing is True
        was_on, calls = [], {"n": 0}

        def no_room(*arguments):
            calls["n"] += 1
            was_on.append(arguments[0].gradient_checkpointing)
            if calls["n"] == 2:
                raise torch.OutOfMemoryError("pretend the card is full")
            return real_micro_step(*arguments)

        globals()["micro_step"] = no_room
        try:
            train(speedy, source(), steps=3, external=False)
        finally:
            globals()["micro_step"] = real_micro_step
        assert was_on[0] is False and was_on[-1] is True, was_on
        events = [json.loads(line) for line in open(folder / "d3" / "metrics.jsonl")]
        back = [e for e in events if e.get("event") == "skipped_update"]
        assert len(back) == 1 and "memory saving turned back on" in back[0]["reason"]
        kept = torch.load(sorted((folder / "d3" / "checkpoints").glob("step_*.pt"))[-1], map_location="cpu", weights_only=True)
        assert kept["saving_memory"] is True and kept["batch_scale"] == 1.0          # the batches were not made smaller
        was_on.clear()
        calls["n"] = 100
        globals()["micro_step"] = no_room
        try:
            again = apply_settings(config("d3", gradient_checkpointing=True, checkpoint_every=1), ["gradient_checkpointing=0"])
            train(again, source(), steps=1, resume=True, external=False)
        finally:
            globals()["micro_step"] = real_micro_step
        assert was_on and all(was_on), was_on                                       # on from its first step this time
        print("\nMEMORY SAVING OFF, AND BACK ON WHEN THE CARD IS FULL, PASSED\n")

        # 4. Big-card settings: real batches, half precision, references, no checkpointing.
        torch.manual_seed(0)
        cfg = config("e", optimizer_device="gpu", precision="bf16", batch_tokens=256,
                     gradient_checkpointing=False, checkpoint_above_tokens=100,
                     attention_chunk_train=0,
                     attention_chunk_inference=0, caption_dropout=0.5)
        run = train(cfg, source(references=3), steps=4, external=False)
        assert all(math.isfinite(r["flow_loss"]) for r in run)
        # 64 picture tokens and a 12-token caption each: three fit in a budget of 256.
        assert run[0]["samples"] == 2 * (256 // (64 + 12)), run[0]["samples"]
        print(f"\nBATCHED BF16 WITH REFERENCES PASSED ({run[0]['samples']} samples per step)\n")

        # 5. Loss falls on a small fixed set.
        torch.manual_seed(0)
        cfg = config("f", lr=1e-3, checkpoint_every=1000, validate_every=0,
                     accumulation_steps=4)
        run = train(cfg, source(), steps=40, external=False)
        early = sum(r["flow_loss"] for r in run[:5]) / 5
        late = sum(r["flow_loss"] for r in run[-5:]) / 5
        assert late < early, (early, late)
        print(f"\nFALLING LOSS PASSED ({early:.3f} -> {late:.3f})")
        print("ALL TRAINER CHECKS PASSED")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adamw-check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--config", help="hardware profile, e.g. configs/a40.yaml")
    parser.add_argument("--model", help="model size, e.g. configs/models/scotgen_s.yaml")
    parser.add_argument("--device")
    parser.add_argument("--run-dir")
    parser.add_argument("--steps", type=int, help="optimiser steps this session")
    parser.add_argument("--new-wave", action="store_true")
    parser.add_argument("--wave-steps", type=int, help="how long a wave that begins in this session is (default: the profile's)")
    parser.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    parser.add_argument("--dataset", type=int, help="frozen dataset version from Data Hearth")
    parser.add_argument("--data-dir", help="where to keep the dataset on this machine")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="change one training setting for this run, e.g. --set lr=5e-5 (may be given several times)")
    parser.add_argument("--cards", type=int, help="cards on this machine to train on at once (default 1)")
    parser.add_argument("--memorise", type=int, metavar="PHOTOS",
                        help="the memorising test: learn this many photos by heart, report whether the loss fell, save nothing")
    parser.add_argument("--stage", help="the stage of the plan this run was set up as (recorded with the run)")
    parser.add_argument("--recipe", type=int, help="the version of the stage recipes it was set up under")
    parser.add_argument("--references", type=float,
                        help="share of batches that carry reference images, 0 to 1 (default: the profile's)")
    args = parser.parse_args()

    if args.adamw_check:
        test_adamw_agreement()
    elif args.self_test:
        self_test()
    else:
        config = load_config(args.config) if args.config else TrainConfig()
        if args.model:
            load_model_file(config, args.model)
        if args.device:
            config.device = args.device
        if args.run_dir:
            config.run_dir = args.run_dir

        if args.dataset is not None:
            config.dataset = args.dataset
        if args.data_dir:
            config.data_dir = args.data_dir
        if args.references is not None:
            config.reference_share = min(max(args.references, 0.0), 1.0)
        if args.cards:
            config.cards = max(1, min(int(args.cards), 8))
        apply_settings(config, args.set)
        config.stage, config.recipe = args.stage, args.recipe
        config.changed = [pair.split("=", 1)[0] for pair in args.set]
        if args.set:
            print("Settings changed for this run: " + ", ".join(args.set), flush=True)

        if args.memorise:
            if config.dataset:
                from scotgen.data import PhotoSource
                source = PhotoSource.from_r2(
                    config.dataset, config.data_dir, config.crop_tiers, config.crop_mix, take=args.memorise,
                    all_training=True, patch=model_setting(config, "patch_size"),
                    text_dim=model_setting(config, "text_embed_dim"))
            else:                               # no dataset: made-up pictures, which test the trainer just as well
                smallest = min(config.crop_mix, key=lambda name: config.crop_tiers[name])
                source = make_synthetic_source(config, tiers={smallest: config.crop_tiers[smallest]}, mix={smallest: 1.0})
                source.images = min(source.images, args.memorise)
            report = memorise(config, source, photos=args.memorise, steps=args.steps or 1500)
            report["dataset"] = config.dataset or None
            report["profile"] = {"config": args.config}
            report["model"]["file"] = args.model
            reporter = Reporter.from_env()
            if reporter.enabled:
                try:
                    reporter._call("POST", "/measurements", report)
                except OSError as error:
                    print(f"Could not send the result to the studio ({error}).", flush=True)
            raise SystemExit(3 if report["verdict"] == "stuck" else 0)

        if config.dataset:
            from scotgen.data import PhotoSource
            source = PhotoSource.from_r2(
                config.dataset, config.data_dir, config.crop_tiers, config.crop_mix,
                patch=model_setting(config, "patch_size"),
                text_dim=model_setting(config, "text_embed_dim"),
                reference_share=config.reference_share, reference_count=config.reference_count,
                reference_side=config.reference_side, short_caption_share=config.short_caption_share)
            if config.largest_view:
                wanted = [name for name, share in sizes_allowed(config).items() if share > 0]
                if not any(name in source.tier_names for name in wanted):
                    raise SystemExit(
                        f"This run is set to train at {config.largest_view} px at most, and dataset v{config.dataset} has no "
                        "photo stored at that size. In Gathering, Encode adds the 512 px size to photos prepared before "
                        "it existed; then freeze a new dataset in Data Hearth and start again with it.")
                print(f"Largest size: {config.largest_view} px. Views used: {', '.join(wanted)}.", flush=True)
            print(f"Short prompts: {config.short_caption_share:.0%} of captions are cut to their opening. "
                  + (f"References: on, in {source.reference_share:.0%} of batches, up to "
                     f"{config.reference_count} per photo."
                     if source.reference_share > 0 else "References: off."), flush=True)
        else:
            print("NOTE: no dataset was given, so this run trains on placeholder data. "
                  "Pass --dataset N to train on a frozen dataset.", flush=True)
            source = make_synthetic_source(config)
        train(config, source, steps=args.steps, resume=not args.fresh, new_wave=args.new_wave, wave_steps=args.wave_steps,
              diary="auto" if config.dataset else None)
