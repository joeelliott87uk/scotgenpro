"""
The Training Diary: pictures the model draws as it learns.

At intervals during training, the same fixed prompts are drawn with the same
starting noise, using the averaged (EMA) weights, and sent to the lab. Laid out
side by side, they show the model improving in a way a loss number cannot.

Pictures are drawn as whole frames at about 1K (the quarter-size view the model
trains on most), which is quick and uses little memory beside a training run.
The prompts are read by the text encoder once, before training starts; the
codec that turns latents into pixels is loaded only while pictures are drawn.

Drawing must never stop a training run: every failure here is caught, reported
in one line, and training carries on.

    python -m scotgen.sample --self-test
"""

import argparse
import io
import os
import time

import torch

from scotgen.model import inference_timesteps

SIZES = {"landscape": (21, 32), "portrait": (32, 21), "square": (26, 26)}     # token rows, columns
VIEW_SCALE = 4.0            # these are whole pictures at quarter size, as in training
# Full-size drawings: the same pictures at half size (2K) and native size (4K). A 4K picture
# is sixteen times the tokens of a 1K one, so only a couple are drawn, and less often.
FULL_SIZES = {"2k": 2.0, "4k": 1.0}         # label -> view scale
FULL_OFFSET = {"2k": 100, "4k": 200}        # where they sit in a step's list, after the 1K pictures
STEPS = 28
GUIDANCE = 4.0
DECODE_TILES = (96, 64, 48, 32)     # latent pixels; 96 = a 1536 px tile


@torch.no_grad()
def draw_latent(model, text, null_text, rows, columns, seed, device, steps=STEPS, guidance=GUIDANCE,
                scale=VIEW_SCALE, autocast=None, references=None):
    """
    Rectified-flow sampling from noise (t = 0) to a clean latent (t = 1), with
    classifier-free guidance against the empty caption. Returns [1, C, h, w] on the CPU,
    still in the trainer's normalised units. `references`: [1, K, C, h, w] clean reference
    pictures, normalised like a target; both passes see them, so the guidance is on the words alone.
    """
    patch = model.patch_size
    generator = torch.Generator().manual_seed(int(seed))          # CPU noise: the same on any card
    x = torch.randn(1, model.latent_channels, rows * patch, columns * patch, generator=generator).to(device)
    times = inference_timesteps(steps, rows * columns, model.token_pixels)
    text, null_text = text.to(device), null_text.to(device)
    shown = {} if references is None else {"references": references.to(device)}
    for index in range(steps):
        t = times[index].reshape(1).to(device)
        with autocast() if autocast else torch.autocast("cpu", enabled=False):
            wanted = model(x, text, t, scale=scale, **shown)
            plain = model(x, null_text, t, scale=scale, **shown)
        velocity = plain.float() + guidance * (wanted.float() - plain.float())
        x = x + (times[index + 1] - times[index]).item() * velocity
    return x.float().cpu()


def decode_in_tiles(decode, latent, sizes=DECODE_TILES):
    """Latent to pixels in pieces no larger than a tile, falling to smaller tiles on any failure."""
    from scotgen.codec_test import tiled
    last = None
    for tile in sizes:
        try:
            if max(latent.shape[-2:]) <= tile:
                return decode(latent)
            return tiled(decode, latent, tile, max(tile // 8, 2), 16)
        except (AssertionError, RuntimeError) as error:
            last = error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise last


def to_jpeg(pixels, quality=92):
    """[1, 3, H, W] in -1..1 -> JPEG bytes."""
    from PIL import Image
    array = ((pixels[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    out = io.BytesIO()
    Image.fromarray(array).save(out, "JPEG", quality=quality)
    return out.getvalue()


# ============================================================
# SCORES (two honest numbers per step, so progress is not only judged by eye)
# ============================================================

def joined_score(pixels, token=32):
    """
    0 to 100: have the patches joined up into one picture?

    ScotGen draws in 32-pixel patches. Early on each patch is drawn on its own, so the
    picture is a grid of squares: neighbouring pixels differ far more across a patch
    edge than inside a patch. This compares the two. A photograph scores about 100
    (its patch edges are no different from anywhere else); a grid of flat squares
    scores near 0; ScotGen's first picture at step 100 scored 42.
    """
    gray = pixels.float().mean(1, keepdim=True)
    across = (gray[..., :, 1:] - gray[..., :, :-1]).abs().mean(dim=(0, 1, 2))      # each gap between columns
    down = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean(dim=(0, 1, 3))

    def edge_ratio(line):
        edge = torch.arange(len(line)) % token == token - 1
        return float(line[edge].mean() / line[~edge].mean().clamp(min=1e-6))

    worst = max((edge_ratio(across) + edge_ratio(down)) / 2, 1e-6)
    return round(100.0 * min(1.0, 1.0 / worst), 1)


class Likeness:
    """
    0 to 100: how close are the drawings, taken together, to your photos?

    Measured in DINOv2's description of a picture (the same one that guides
    training), patch by patch. The training photos set the scale; the held-back
    photos, which are real and unseen, set what 100 means. A step's drawings score
    100 if they are as close to the training photos as real held-back photos are,
    50 if twice as far. It sees structure and texture, not whether a prompt was
    followed, and it is a rough guide: a few hundred patches is a small sample.
    """

    def __init__(self, training, held_out):
        """training, held_out: [N, D] patch features from real photos."""
        self.mean = training.float().mean(0)
        self.spread = training.float().std(0).clamp_min(1e-4)
        self.floor = max(self.distance(held_out), 1e-6)

    def distance(self, features):
        standard = (features.float() - self.mean) / self.spread
        return float((standard.mean(0).square() + (standard.std(0) - 1).square()).mean().sqrt())

    def __call__(self, features):
        return round(100.0 * min(1.0, self.floor / max(self.distance(features), 1e-6)), 1)

    @classmethod
    def from_source(cls, source, photos=96, patches=64):
        """Built from the dataset's stored features at about 1K, the size the diary draws at."""
        def sample(entries):
            rows = []
            for photo in entries:
                scales = source.scales_of(photo)
                fits = [scale for scale, (r, c) in scales.items() if r * c <= 1200]
                grid = source.part(photo, f"s{fits[0] if fits else list(scales)[-1]}")["dino"].float()
                flat = grid.reshape(-1, grid.shape[-1])
                rows.append(flat[torch.randperm(len(flat))[:patches]])
            return torch.cat(rows)

        held = source.held_out
        if len(held) < 2:
            return None
        order = torch.randperm(len(source.training))[:photos].tolist()
        return cls(sample([source.training[index] for index in order]), sample(held))


class Diary:
    """Draws the fixed prompts and hands the pictures to the lab."""

    def __init__(self, prompts, states, mean, spread, every=100, make_codec=None, upload=None,
                 report=None, run_name="run", log=print, check=None, likeness=None, make_teacher=None,
                 full_every=0, full_prompts=2):
        self.prompts, self.states = prompts, states          # [{"text", "orientation"}], [tensor [T, D]]
        self.mean, self.spread = mean, spread                # per-channel, shaped [C, 1, 1]
        self.every, self.run_name, self.log = every, run_name, log
        self.make_codec, self.upload, self.report = make_codec, upload, report
        # The codec check: one held-back photo through the codec and back, once per session.
        # check = {"pick": () -> (photo id, stored latent) or None, "upload": bytes -> key,
        #          "report": dict -> None}
        self.check, self.checked = check, False
        # Scores: likeness needs the DINOv2 reader (loaded only while scoring) and a Likeness.
        self.likeness, self.make_teacher = likeness, make_teacher
        # Full-size drawings of the first `full_prompts` prompts, every `full_every` steps and at a session's end.
        self.full_every, self.full_prompts = full_every, full_prompts
        self.steps = STEPS                           # sampling steps per picture

    def full_due(self, step, last_step):
        return self.full_every > 0 and self.full_prompts > 0 and (step % self.full_every == 0 or step == last_step)

    def score(self, items, pictures):
        """Adds {"joined", "likeness"} to each item. Never raises; a score that cannot be made is left out."""
        try:
            for item, pixels in zip(items, pictures):
                item["scores"] = {"joined": joined_score(pixels)}
        except Exception as error:
            self.log(f"Diary: the pictures could not be scored ({type(error).__name__}: {error}).")
            return
        if self.likeness is None or self.make_teacher is None:
            return
        teacher = None
        try:
            teacher = self.make_teacher()
            features = torch.cat([teacher(pixels).float().reshape(-1, self.likeness.mean.shape[0])
                                  for pixels in pictures])
            value = self.likeness(features)
            for item in items:
                item["scores"]["likeness"] = value       # one figure for the step: the drawings taken together
        except Exception as error:
            self.log(f"Diary: likeness could not be measured ({type(error).__name__}: {error}).")
        finally:
            del teacher
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def codec_check(self, codec):
        """
        Decode a real photo's stored latent, so the diary can show what the codec
        gives back when its input is right. If the model's drawings look wrong and
        this looks right, the model is still learning; the codec is fine.
        Never raises, and is not tried twice.
        """
        if self.check is None or self.checked:
            return
        self.checked = True
        try:
            picked = self.check["pick"]()
            if picked is None:
                return
            photo_id, latent = picked
            pixels = decode_in_tiles(codec.decode, latent)
            key = self.check["upload"](to_jpeg(pixels, quality=95))
            self.check["report"]({"photo_id": photo_id, "key": key,
                                  "width": pixels.shape[-1], "height": pixels.shape[-2]})
            self.log(f"Diary: codec check drawn from photo {photo_id} "
                     f"({pixels.shape[-1]} x {pixels.shape[-2]}).")
        except Exception as error:
            self.log(f"Diary: the codec check could not be drawn ({type(error).__name__}: {error}).")

    def due(self, step, last_step):
        return bool(self.prompts) and self.every > 0 and (step % self.every == 0 or step == last_step)

    moved = None                    # set by make_diary: tells the lab each picture drawn, so a long drawing is seen to be moving
    drawn = 0

    def _tick(self):
        self.drawn += 1
        if self.moved is not None:
            try:
                self.moved(self.drawn)
            except Exception:
                pass

    def draw(self, model, optimizer, ema, cfg, device, step, wave, autocast=None, null_text=None, last_step=None):
        """Draw every prompt with the EMA weights (and a few at full size when due). Never raises."""
        began = time.time()
        was_training = model.training
        swapped = False
        try:
            optimizer.push(ema.shadow)
            swapped = True
            model.eval()
            if null_text is None:
                null_text = torch.zeros(1, 1, self.states[0].shape[-1])
            latents = []
            for index, (prompt, state) in enumerate(zip(self.prompts, self.states)):
                rows, columns = SIZES.get(prompt.get("orientation"), SIZES["landscape"])
                latents.append(draw_latent(model, state.float().unsqueeze(0), null_text, rows, columns,
                                           seed=1000 + index, device=device, steps=self.steps, autocast=autocast))
                self._tick()
            # The same pictures at 2K and native 4K: the same seed and prompt, more tokens.
            large = []
            if self.full_due(step, last_step):
                for index, (prompt, state) in enumerate(list(zip(self.prompts, self.states))[:self.full_prompts]):
                    rows, columns = SIZES.get(prompt.get("orientation"), SIZES["landscape"])
                    for label, scale in FULL_SIZES.items():
                        grow = int(VIEW_SCALE / scale)
                        try:
                            large.append((index, label, draw_latent(
                                model, state.float().unsqueeze(0), null_text, rows * grow, columns * grow,
                                seed=1000 + index, device=device, steps=self.steps, scale=scale, autocast=autocast)))
                            self._tick()
                        except Exception as error:   # a size that does not fit the card is left out, not fatal
                            self.log(f"Diary: the {label.upper()} drawing of prompt {index + 1} was not made "
                                     f"({type(error).__name__}: {error}).")
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
            optimizer.push()                         # training weights back before the codec takes memory
            swapped = False
            model.train(was_training)

            codec = self.make_codec()
            items, pictures = [], []
            try:
                for index, (prompt, latent) in enumerate(zip(self.prompts, latents)):
                    pixels = decode_in_tiles(codec.decode, latent * self.spread + self.mean)
                    pictures.append(pixels.float().cpu())
                    key = self.upload(self.run_name, step, index, to_jpeg(pixels))
                    items.append({"index": index, "prompt": prompt["text"], "key": key,
                                  "width": pixels.shape[-1], "height": pixels.shape[-2]})
                for index, label, latent in large:
                    try:
                        pixels = decode_in_tiles(codec.decode, latent * self.spread + self.mean)
                        key = self.upload(self.run_name, step, f"{index:02d}_{label}", to_jpeg(pixels))
                        items.append({"index": FULL_OFFSET[label] + index, "prompt": self.prompts[index]["text"],
                                      "key": key, "width": pixels.shape[-1], "height": pixels.shape[-2],
                                      "scores": {"joined": joined_score(pixels.float().cpu())}})
                    except Exception as error:
                        self.log(f"Diary: a {label.upper()} drawing could not be decoded or stored "
                                 f"({type(error).__name__}: {error}).")
                self.codec_check(codec)
            finally:
                del codec
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.score(items[:len(pictures)], pictures)   # the 1K pictures; after the codec has given its memory back
            self.report(step, wave, items)
            joined = [item["scores"]["joined"] for item in items if "scores" in item]
            like = next((item["scores"]["likeness"] for item in items if "likeness" in item.get("scores", {})), None)
            marks = (f"; joined up {sum(joined) / len(joined):.0f}" if joined else "") \
                + (f", like your photos {like:.0f}" if like is not None else "")
            extra = f" and {len(items) - len(pictures)} at full size" if len(items) > len(pictures) else ""
            self.log(f"Diary: drew {len(pictures)} pictures{extra} at step {step} ({time.time() - began:.0f}s{marks})")
            return items
        except Exception as error:                   # the diary is never worth a training run
            self.log(f"Diary: could not draw at step {step} ({type(error).__name__}: {error}); training continues")
            return None
        finally:
            if swapped:
                optimizer.push()
            model.train(was_training)


def make_diary(cfg, source, reporter, run_name, log=print, prefix_text=""):
    """
    Build the diary for a real run: read the prompts from the lab, turn them into
    text states (the encoder is loaded for this and freed again), and wire up R2
    and the lab. Returns None, with one line saying why, if any part is missing.
    """
    try:
        if not getattr(cfg, "sample_every", 0):
            return None
        if not hasattr(source, "mean"):
            log("Diary: off, because this run is not training on a frozen dataset.")
            return None
        if not reporter.enabled:
            log("Diary: off, because the lab is not connected.")
            return None
        prompts = reporter._call("GET", "/diary/prompts", None)
        if not prompts:
            log("Diary: off, because there are no prompts.")
            return None

        from scotgen.prepare import TextEncoder, release
        from scotgen.storage import r2_client
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder = TextEncoder(device)
        if prefix_text:                              # a LoRA's trigger goes in front, as it does in its captions
            prompts = [{**prompt, "text": prefix_text + prompt["text"]} for prompt in prompts]
        states = [encoder(prompt["text"]) for prompt in prompts]
        release(encoder)

        client, bucket = r2_client(), os.environ.get("R2_BUCKET_MEDIA")
        prefix = os.environ.get("R2_PREFIX", "scotgen").strip("/")
        if client is None or not bucket:
            log("Diary: off, because storage is not connected.")
            return None

        def upload(run, step, index, data):
            name = index if isinstance(index, str) else f"{index:02d}"      # "03", or "00_4k" at full size
            key = f"{prefix}/runs/{run}/samples/step_{step:07d}/{name}.jpg"
            client.put_object(Bucket=bucket, Key=key, Body=data, ContentType="image/jpeg")
            return key

        def report(step, wave, items):
            from scotgen.report import patiently
            patiently(lambda: reporter._call("POST", f"/runs/{reporter.run_id}/samples",
                                             {"step": step, "wave": wave, "items": items}))

        def make_codec():
            from scotgen.codec_test import KVAECodec
            from scotgen.prepare import CODEC_MODEL
            return KVAECodec(CODEC_MODEL, os.environ.get("KVAE_CODE", "/workspace/kvae"), device)

        def pick():
            """The first held-back photo, at its largest stored size up to about 2K."""
            for photo in getattr(source, "held_out", []):
                scales = source.scales_of(photo)                 # largest first
                fits = [scale for scale, (rows, columns) in scales.items() if rows * columns <= 4608]
                scale = fits[0] if fits else list(scales)[-1]
                # Stored latents are in the codec's own units; only the trainer normalises them.
                return photo["id"], source.part(photo, f"s{scale}")["latent"].float().unsqueeze(0)
            return None

        def upload_check(data):
            key = f"{prefix}/runs/{run_name}/samples/codec_check.jpg"
            client.put_object(Bucket=bucket, Key=key, Body=data, ContentType="image/jpeg")
            return key

        def report_check(details):
            from scotgen.report import patiently
            patiently(lambda: reporter._call("POST", f"/runs/{reporter.run_id}/codec-check", details))

        log(f"Diary: {len(prompts)} prompts, drawn every {cfg.sample_every} steps.")
        likeness = None
        try:
            likeness = Likeness.from_source(source)
        except Exception as error:
            log(f"Diary: likeness will not be measured ({type(error).__name__}: {error}).")

        def make_teacher():
            from scotgen.prepare import Teacher
            return Teacher(device)

        diary = Diary(prompts, states, source.mean, source.spread, cfg.sample_every,
                     make_codec, upload, report, run_name, log,
                     check={"pick": pick, "upload": upload_check, "report": report_check},
                     likeness=likeness, make_teacher=make_teacher,
                     full_every=getattr(cfg, "sample_full_every", 0), full_prompts=getattr(cfg, "sample_full_prompts", 2))
        diary.moved = lambda count: reporter.progress("drawing", count)
        return diary
    except Exception as error:
        log(f"Diary: off ({type(error).__name__}: {error}); training continues without it.")
        return None


# ============================================================
# SELF-TEST (tiny model, stand-ins for the codec, storage and lab)
# ============================================================

def self_test():
    import tempfile
    from pathlib import Path

    from scotgen import train as trainer
    from scotgen.data import PhotoSource, write_test_dataset
    from scotgen.model import TINY, ScotGen

    torch.manual_seed(0)
    model = ScotGen(**TINY).eval()
    with torch.no_grad():                            # a live model: open the gates and the output head
        for name, parameter in model.named_parameters():
            if name.endswith("table"):
                parameter[2] += 1.0
        model.output_projection.weight.normal_(std=0.02)
    text, null = torch.randn(1, 6, 128), torch.zeros(1, 1, 128)

    # The same seed gives the same picture; another seed or another prompt gives a different one;
    # guidance changes the result.
    first = draw_latent(model, text, null, 6, 8, seed=7, device=torch.device("cpu"), steps=4)
    assert tuple(first.shape) == (1, 64, 12, 16) and torch.isfinite(first).all()
    assert torch.equal(first, draw_latent(model, text, null, 6, 8, seed=7, device=torch.device("cpu"), steps=4))
    assert not torch.equal(first, draw_latent(model, text, null, 6, 8, seed=8, device=torch.device("cpu"), steps=4))
    assert not torch.allclose(first, draw_latent(model, torch.randn(1, 6, 128), null, 6, 8, 7, torch.device("cpu"), 4))
    assert not torch.allclose(first, draw_latent(model, text, null, 6, 8, 7, torch.device("cpu"), 4, guidance=1.0))
    print("SAMPLING PASSED")

    # Decoding in tiles matches decoding in one piece, and falls to smaller tiles on failure.
    def upsample(latent):
        return torch.nn.functional.interpolate(latent[:, :3], scale_factor=16, mode="nearest")
    big = torch.rand(1, 64, 40, 56)
    assert torch.allclose(decode_in_tiles(upsample, big, (32, 16)), upsample(big), atol=1e-5)
    calls = []

    def fussy(latent):
        calls.append(max(latent.shape[-2:]))
        if calls[-1] > 16:
            raise RuntimeError("too big")
        return upsample(latent)
    assert torch.allclose(decode_in_tiles(fussy, big, (64, 32, 16)), upsample(big), atol=1e-5) and calls[0] == 56
    assert to_jpeg(upsample(big) * 2 - 1)[:3] == b"\xff\xd8\xff"
    print("DECODING PASSED")

    # ---- scores ----
    generator = torch.Generator().manual_seed(3)
    squares = torch.nn.functional.interpolate(torch.rand(1, 3, 6, 8, generator=generator) * 2 - 1,
                                              scale_factor=32, mode="nearest")
    grain = torch.rand(1, 3, 192, 256, generator=generator) * 2 - 1          # no patch structure at all
    part_way = 0.7 * grain + 0.3 * squares
    assert joined_score(squares) < 1 and joined_score(grain) > 95
    assert joined_score(squares) < joined_score(part_way) < joined_score(grain)

    real = torch.randn(4000, 32, generator=generator) * torch.linspace(0.5, 2.0, 32) + 3.0
    more_real = torch.randn(600, 32, generator=generator) * torch.linspace(0.5, 2.0, 32) + 3.0
    likeness = Likeness(real, more_real)
    same = likeness(torch.randn(600, 32, generator=generator) * torch.linspace(0.5, 2.0, 32) + 3.0)
    off = likeness(torch.randn(600, 32, generator=generator) * torch.linspace(0.5, 2.0, 32) + 4.0)
    wild = likeness(torch.randn(600, 32, generator=generator) * 5.0)
    assert same > 60 and wild < off < same and wild < 10, (same, off, wild)
    print(f"SCORES PASSED (real-like {same}, shifted {off}, unrelated {wild})")

    # A real (tiny) training run draws the diary on schedule, with the weights put back after.
    with tempfile.TemporaryDirectory() as folder:
        manifest = write_test_dataset(folder)
        tiers, mix = {"XS": 20, "S": 32}, {"XS": 0.5, "S": 0.5}
        source = PhotoSource(manifest, folder, tiers, mix, text_dim=128, log=lambda *_: None)
        uploaded, reported, loads = {}, [], []

        decoded = []

        class StandInCodec:
            def decode(self, latent):
                decoded.append(latent.clone())
                return upsample(latent).clamp(-1, 1)

        def make_codec():
            loads.append(1)
            return StandInCodec()

        def upload(run, step, index, data):
            uploaded[(step, index)] = data
            name = index if isinstance(index, str) else f"{index:02d}"
            return f"runs/{run}/samples/step_{step:07d}/{name}.jpg"

        prompts = [{"text": "A wide shot of a loch.", "orientation": "landscape"},
                   {"text": "A portrait of a woman.", "orientation": "portrait"}]
        lines = []
        checks = []
        held = source.held_out[0]
        stored = source.part(held, "s1")["latent"].float().unsqueeze(0)
        class StandInTeacher:
            def __call__(self, frame):
                rows, columns = frame.shape[-2] // 32, frame.shape[-1] // 32
                return torch.randn(rows, columns, 128)

        diary = Diary(prompts, [torch.randn(5, 128), torch.randn(7, 128)], source.mean, source.spread,
                      every=2, make_codec=make_codec, upload=upload,
                      report=lambda step, wave, items: reported.append((step, wave, items)),
                      run_name="foundation", log=lines.append,
                      likeness=Likeness.from_source(source), make_teacher=StandInTeacher,
                      check={"pick": lambda: (held["id"], stored),
                             "upload": lambda data: "runs/foundation/samples/codec_check.jpg",
                             "report": checks.append})
        cfg = trainer.TrainConfig(device="cpu", accumulation_steps=2, warmup_steps=2, stable_steps=50,
                                  checkpoint_every=50, validate_every=0, model_kwargs=dict(TINY),
                                  crop_tiers=tiers, crop_mix=mix, batch_tokens=256,
                                  run_dir=str(Path(folder) / "run"))
        records = trainer.train(cfg, source, steps=5, external=False, diary=diary)
        assert len(records) == 5
        assert [step for step, _, _ in reported] == [2, 4, 5], reported          # every 2, and at the end
        assert sorted(uploaded) == [(2, 0), (2, 1), (4, 0), (4, 1), (5, 0), (5, 1)] and len(loads) == 3
        item = reported[0][2][1]
        assert (item["width"], item["height"]) == (21 * 32, 32 * 32) and item["prompt"] == "A portrait of a woman."
        assert item["key"] == "runs/foundation/samples/step_0000002/01.jpg" and reported[0][1] == 1
        # decoded: two prompts at step 2, then the codec check, then two prompts at step 4...
        assert decoded[0].shape == decoded[3].shape and not torch.equal(decoded[0], decoded[3]), \
            "the same prompt should come out differently as the model trains"
        # What reaches the codec is back in the codec's own units (mean 10, spread 2 in this dataset).
        assert 5 < float(decoded[0].mean()) < 15
        assert sum("drew 2 pictures" in line for line in lines) == 3, lines
        # Every picture carries its own "joined up" and the step's "like your photos".
        marks = [entry["scores"] for entry in reported[0][2]]
        assert all(0 <= mark["joined"] <= 100 and 0 <= mark["likeness"] <= 100 for mark in marks)
        drew = next(line for line in lines if "drew 2 pictures" in line)
        assert marks[0]["likeness"] == marks[1]["likeness"] and "joined up" in drew and "like your photos" in drew
        # The codec check: a held-back photo's own stored latent, decoded once, untouched by normalisation.
        assert len(checks) == 1 and checks[0]["photo_id"] == held["id"]
        assert checks[0]["key"].endswith("codec_check.jpg")
        assert (checks[0]["width"], checks[0]["height"]) == (stored.shape[-1] * 16, stored.shape[-2] * 16)
        assert any(torch.equal(seen, stored) for seen in decoded), "the stored latent should reach the codec as it is"
        assert sum("codec check drawn" in line for line in lines) == 1

        # Full size: the first prompt again at 2K and 4K, when due, with the weights still put back after.
        reported.clear(); uploaded.clear(); lines.clear()
        diary.full_every, diary.full_prompts, diary.steps = 2, 1, 2       # two sampling steps: this is a CPU
        cfg.run_dir = str(Path(folder) / "run-full")
        records = trainer.train(cfg, source, steps=2, external=False, diary=diary)
        sizes = {item["index"]: (item["width"], item["height"]) for item in reported[0][2]}
        assert sizes == {0: (32 * 32, 21 * 32), 1: (21 * 32, 32 * 32),
                         100: (64 * 32, 42 * 32), 200: (128 * 32, 84 * 32)}, sizes
        assert (2, "00_2k") in uploaded and (2, "00_4k") in uploaded
        big = next(item for item in reported[0][2] if item["index"] == 200)
        assert big["key"].endswith("step_0000002/00_4k.jpg") and "joined" in big["scores"] and "likeness" not in big["scores"]
        assert any("and 2 at full size" in line for line in lines), lines
        diary.full_every, diary.steps = 0, STEPS

        # A diary that breaks is reported in a line and training carries on to the end.
        def broken():
            raise RuntimeError("codec would not load")
        lines.clear()
        diary.make_codec = broken
        cfg.run_dir = str(Path(folder) / "run2")
        records = trainer.train(cfg, source, steps=3, external=False, diary=diary)
        assert len(records) == 3 and "could not draw at step 2" in lines[0] and "training continues" in lines[0]
    print("\nTRAINING DIARY SELF-TEST PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        parser.print_help()
