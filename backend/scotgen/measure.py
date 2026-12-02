"""
ScotGen hardware measurement: how fast, and does it fit, on this card?

What it does
------------
1. Times raw matrix-multiply speed (idle, then again with the model loaded).
2. Times one training micro-batch (forward + backward) for every crop tier,
   using the trainer's own step and the profile's batch / precision settings.
3. Times one inference pass at the full-frame latent.
4. Runs real trainer steps (accumulation, optimiser, EMA, checkpoint write).
5. Watches GPU memory in the background where the system exposes it.
6. Turns the numbers into time per optimiser step and per wave, flags tiers
   that fail or spill out of VRAM, and suggests an adjusted crop mix.
7. Saves everything as JSON for the dashboard's time estimates.

Tiers, mix, batch size, precision, accumulation and wave length all come from
the hardware profile; flags below only override it.

Examples
--------
    python -m scotgen.measure --config configs/a40.yaml --model configs/models/scotgen_s.yaml
    python -m scotgen.measure --config configs/a40.yaml --references 30
    python -m scotgen.measure --config configs/a40.yaml --tiers S:128:0.7,M:192:0.3
"""

import argparse
import dataclasses
import gc
import glob
import json
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path

import torch

from scotgen import train as trainer
from scotgen.model import ScotGen, architecture_fingerprint, get_device
from scotgen.report import Reporter

GIB = 1024 ** 3


# ============================================================
# GPU MEMORY PROBES
# ============================================================

class MemoryProbe:
    """
    Tracks peak GPU memory. `dedicated` is real VRAM. `shared` is system RAM
    the driver borrows when VRAM is full, which is what makes a step crawl.
    """

    name = "none"
    available = False

    def __init__(self):
        self.baseline = None
        self._peak = None
        self._start = None
        self._lock = threading.Lock()

    def start(self):
        return self

    def stop(self):
        pass

    def _update(self, dedicated, shared):
        with self._lock:
            if self.baseline is None:
                self.baseline = (dedicated, shared)
            if self._peak is None:
                self._start = (dedicated, shared)
                self._peak = [dedicated, shared]
            else:
                self._peak[0] = max(self._peak[0], dedicated)
                if shared is not None:
                    self._peak[1] = max(self._peak[1] or 0.0, shared)

    def reset(self, wait=2.5):
        """Start a new stage and wait for one fresh sample, so growth is measured from here."""
        with self._lock:
            self._peak = None
        deadline = time.time() + (wait if self.available else 0)
        while time.time() < deadline:
            with self._lock:
                if self._peak is not None:
                    return
            time.sleep(0.1)

    def peak(self):
        """Memory in use since the last reset: peak, and the level the stage started at."""
        with self._lock:
            if self._peak is None:
                return None
            return {"dedicated_gb": self._peak[0], "shared_gb": self._peak[1],
                    "start_dedicated_gb": self._start[0], "start_shared_gb": self._start[1]}


class CudaProbe(MemoryProbe):
    name = "torch.cuda"
    available = True

    def start(self):
        self.baseline = (torch.cuda.memory_allocated() / GIB, None)
        return self

    def reset(self, wait=0):
        torch.cuda.reset_peak_memory_stats()
        self._start = (torch.cuda.memory_allocated() / GIB, None)

    def peak(self):
        return {"dedicated_gb": torch.cuda.max_memory_allocated() / GIB, "shared_gb": None,
                "start_dedicated_gb": self._start[0], "start_shared_gb": None}


class SysfsProbe(MemoryProbe):
    """Linux amdgpu: /sys/class/drm/card*/device/mem_info_vram_used."""

    name = "amdgpu sysfs"
    interval = 0.5

    def __init__(self):
        super().__init__()
        self._files = glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")
        self.available = bool(self._files)
        self._running = False

    def _read(self):
        best = (0.0, 0.0)
        for path in self._files:
            try:
                vram = int(Path(path).read_text()) / GIB
                gtt = int(Path(path.replace("vram_used", "gtt_used")).read_text()) / GIB
            except (OSError, ValueError):
                continue
            best = max(best, (vram, gtt))
        return best

    def _loop(self):
        while self._running:
            self._update(*self._read())
            time.sleep(self.interval)

    def start(self):
        self._update(*self._read())
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def stop(self):
        self._running = False


def parse_typeperf_header(line):
    """Column index -> (adapter, 'dedicated' | 'shared') for a typeperf CSV header."""
    columns = {}
    for index, cell in enumerate(line.strip().split('","')):
        cell = cell.strip('"')
        if "GPU Adapter Memory(" not in cell:
            continue
        adapter = cell.split("GPU Adapter Memory(")[1].split(")")[0]
        kind = "dedicated" if cell.endswith("Dedicated Usage") else "shared"
        columns[index] = (adapter, kind)
    return columns


def parse_typeperf_row(line, columns):
    """(dedicated_gb, shared_gb) of the busiest adapter, or None."""
    cells = [cell.strip('"') for cell in line.strip().split('","')]
    adapters = {}
    for index, (adapter, kind) in columns.items():
        try:
            adapters.setdefault(adapter, {})[kind] = float(cells[index]) / GIB
        except (IndexError, ValueError):
            continue
    usable = [a for a in adapters.values() if "dedicated" in a]
    if not usable:
        return None
    busiest = max(usable, key=lambda a: a["dedicated"])
    return busiest["dedicated"], busiest.get("shared", 0.0)


class WindowsCounterProbe(MemoryProbe):
    """Windows performance counters (the numbers Task Manager shows), via typeperf."""

    name = "Windows GPU counters"
    counters = [r"\GPU Adapter Memory(*)\Dedicated Usage",
                r"\GPU Adapter Memory(*)\Shared Usage"]

    def __init__(self):
        super().__init__()
        self._process = None

    def _loop(self):
        columns = None
        for line in self._process.stdout:
            if "GPU Adapter Memory(" in line and columns is None:
                columns = parse_typeperf_header(line)
            elif columns:
                sample = parse_typeperf_row(line, columns)
                if sample:
                    self._update(*sample)

    def start(self):
        try:
            self._process = subprocess.Popen(
                ["typeperf", *self.counters, "-si", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except OSError:
            return self
        threading.Thread(target=self._loop, daemon=True).start()

        deadline = time.time() + 8          # wait for the first sample
        while self.baseline is None and time.time() < deadline:
            time.sleep(0.2)
        self.available = self.baseline is not None
        return self

    def stop(self):
        if self._process:
            self._process.terminate()


def make_probe(device):
    if device.type == "cuda":
        return CudaProbe().start()
    if platform.system() == "Windows":
        return WindowsCounterProbe().start()
    if platform.system() == "Linux":
        probe = SysfsProbe()
        return probe.start() if probe.available else probe
    return MemoryProbe()


# ============================================================
# ARGUMENT HELPERS
# ============================================================

def parse_tiers(text):
    """
    'S:64:0.6,M:96:0.3,L:128:0.1' -> ({'S': 64, ...}, {'S': 0.6, ...}).
    Each item is name:latent_size[:weight]; a missing weight counts as 1.
    Crops are square.
    """
    sizes, weights = {}, {}
    for item in text.split(","):
        parts = item.strip().split(":")
        sizes[parts[0]] = int(parts[1])
        weights[parts[0]] = float(parts[2]) if len(parts) > 2 else 1.0
    total = sum(weights.values())
    return sizes, {name: weight / total for name, weight in weights.items()}


def parse_mix(text, tiers):
    """'S:0.7,M:0.3' -> normalised weights, overriding those in --tiers."""
    mix = {name: 0.0 for name in tiers}
    for item in text.split(","):
        name, weight = item.strip().split(":")
        if name not in tiers:
            raise ValueError(f"--mix names tier '{name}', which is not in --tiers")
        mix[name] = float(weight)
    total = sum(mix.values())
    return {name: weight / total for name, weight in mix.items()}


def normalise(mix, keep):
    total = sum(weight for name, weight in mix.items() if name in keep)
    if total <= 0:
        return {name: 1.0 / len(keep) for name in keep}
    return {name: mix[name] / total for name in keep}


# ============================================================
# MEASUREMENTS
# ============================================================

def matmul_tflops(cfg, device, size, repeats=3):
    """Raw matrix-multiply speed at the profile's precision, in TFLOPS. None if it fails."""
    try:
        a = torch.randn(size, size).to(device)
        b = torch.randn(size, size).to(device)
        with trainer.autocast(cfg, device):
            (a @ b).flatten()[0].item()                 # warm-up
            start = time.perf_counter()
            for _ in range(repeats):
                (a @ b).flatten()[0].item()
        seconds = (time.perf_counter() - start) / repeats
        return 2 * size ** 3 / seconds / 1e12
    except RuntimeError:
        return None


def forward_flops(model, image_tokens, text_tokens):
    """
    Approximate FLOPs of one forward pass: every Linear layer on the tokens it
    sees, plus the attention products. Good to roughly 10 to 20%.
    """
    everything = image_tokens + text_tokens
    total = 0.0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.startswith("single_blocks"):
            tokens = everything
        elif ".image_" in name:
            tokens = image_tokens
        elif ".text_" in name or name.startswith("text_"):
            tokens = text_tokens
        else:
            continue
        total += 2 * module.weight.numel() * tokens
    blocks = len(model.dual_blocks) + len(model.single_blocks)
    total += blocks * 4 * everything * everything * model.hidden_size   # QK^T and attention x V
    return total


def sync(model):
    """Force the device to finish its queued work."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.flatten()[0].item()
            return


def measure_tier(model, source, size, cfg, device, probe, steps, warmup):
    """Seconds per training micro-batch at one crop size, using the trainer's own step."""
    tokens = (size // model.config["patch_size"]) ** 2
    batch_size = max(1, cfg.batch_tokens // tokens)
    result = {"latent": size, "tokens": tokens, "batch": batch_size, "ok": False}
    source.crop_sizes, source.crop_weights = (size,), None
    repa_w = trainer.repa_weight(cfg, 1)
    probe.reset()

    try:
        timings = []
        for index in range(warmup + steps):
            model.zero_grad(set_to_none=True)
            start = time.perf_counter()
            loss, _, _ = trainer.micro_step(
                model, source.train_batch(cfg.batch_tokens), source, cfg, device, repa_w
            )
            value = loss.item()
            (loss / cfg.accumulation_steps).backward()
            sync(model)
            if index >= warmup:
                timings.append(time.perf_counter() - start)
        if value != value:
            raise RuntimeError("loss was NaN")
        result.update(ok=True, seconds=sum(timings) / len(timings),
                      fastest=min(timings), slowest=max(timings))
    except RuntimeError as error:
        result["error"] = str(error).splitlines()[0][:200]

    model.zero_grad(set_to_none=True)
    result["memory"] = probe.peak()
    return result


@torch.no_grad()
def measure_inference(model, size, text_tokens, cfg, device, probe, references=0,
                      reference_size=32, repeats=2):
    """Seconds for one denoising pass at the full-frame latent."""
    config = model.config
    result = {"latent": size, "ok": False}
    probe.reset()
    model.eval()
    try:
        x = torch.randn(1, config["latent_channels"], size, size).to(device)
        text = torch.randn(1, text_tokens, config["text_embed_dim"]).to(device)
        t = torch.tensor([0.5]).to(device)
        refs = None
        if references:
            refs = torch.randn(1, references, config["latent_channels"],
                               reference_size, reference_size).to(device)

        timings = []
        for index in range(repeats + 1):            # first pass is warm-up
            start = time.perf_counter()
            with trainer.autocast(cfg, device):
                model(x, text, t, references=refs).flatten()[0].item()
            if index > 0:
                timings.append(time.perf_counter() - start)
        seconds = sum(timings) / len(timings)
        tokens = (size // config["patch_size"]) ** 2
        tokens += references * (reference_size // config["patch_size"]) ** 2
        result.update(ok=True, seconds=seconds, references=references,
                      tflops=forward_flops(model, tokens, text_tokens) / seconds / 1e12)
    except RuntimeError as error:
        result["error"] = str(error).splitlines()[0][:200]
    model.train()
    result["memory"] = probe.peak()
    return result


def run_trainer(cfg, tiers, mix, text_tokens, steps, probe, folder, references=0,
                reference_size=32):
    """Real trainer steps with the crop mix. Returns timings from its metrics."""
    probe.reset()
    source = trainer.make_synthetic_source(cfg, text_tokens, tiers, mix,
                                           references, reference_size)
    run_cfg = dataclasses.replace(
        cfg, run_dir=str(folder), checkpoint_every=10 ** 9, validate_every=0,
    )
    result = {"ok": False, "steps": steps, "accumulation": cfg.accumulation_steps}
    try:
        history = trainer.train(run_cfg, source, steps=steps, resume=False, external=False)
        count = len(history)
        result.update(
            ok=True,
            step_seconds=sum(r["step_s"] for r in history) / count,
            micro_seconds=sum(r["micro_steps_s"] for r in history) / count
            / cfg.accumulation_steps,
            round_trip_seconds=sum(r["step_s"] - r["micro_steps_s"] for r in history) / count,
            grad_to_cpu_seconds=sum(r.get("grad_to_cpu_s", 0.0) for r in history) / count,
            adamw_seconds=sum(r["adamw_s"] for r in history) / count,
            weights_to_gpu_seconds=sum(r.get("weights_to_gpu_s", 0.0) for r in history) / count,
            samples_per_step=sum(r["samples"] for r in history) / count,
            checkpoint_seconds=history[-1].get("checkpoint_s"),
            final_loss=history[-1]["flow_loss"],
        )
    except RuntimeError as error:
        result["error"] = str(error).splitlines()[0][:200]
    result["memory"] = probe.peak()
    return result


# ============================================================
# ANALYSIS
# ============================================================

def analyse(report, args, cfg):
    """Adds warnings, per-wave estimates and a recommended mix to the report."""
    tiers = report["tiers"]
    mix = report["mix"]
    ran = {name: t for name, t in tiers.items() if t["ok"]}
    warnings = []
    flagged = set(name for name in tiers if not tiers[name]["ok"])

    for name in flagged:
        warnings.append(f"Tier {name} failed: {tiers[name].get('error', 'unknown error')}")

    # DirectML keeps freed memory reserved, so "VRAM in use" stays high once it
    # has been high. Only growth of SHARED memory during a tier points at a spill.
    full = []
    for name, tier in ran.items():
        memory = tier.get("memory")
        if not memory:
            continue
        if args.vram_gb and memory["dedicated_gb"] > args.vram_limit * args.vram_gb:
            full.append(name)
        if memory["shared_gb"] is not None:
            grown = memory["shared_gb"] - (memory["start_shared_gb"] or 0.0)
            if grown > args.spill_gb:
                warnings.append(
                    f"Tier {name} pushed another {grown:.1f} GB into shared memory while "
                    f"it ran: it does not fit in VRAM."
                )
                flagged.add(name)
    notes = []
    if full:
        if report["device"].startswith("cuda"):
            notes.append(
                f"These views used more than {args.vram_limit:.0%} of the card's "
                f"{args.vram_gb:.0f} GB before the optimiser and EMA were added "
                f"({', '.join(full)}). Lower batch_tokens or checkpoint_above_tokens."
            )
        else:
            notes.append(
                f"VRAM shows as full ({', '.join(full)}). DirectML keeps freed memory "
                f"reserved, so on its own this does not mean a view failed to fit; the "
                f"speed checks below are what count."
            )

    device_speed = report.get("device_speed") or {}
    idle, loaded = device_speed.get("idle_tflops"), device_speed.get("loaded_tflops")
    if idle and loaded and loaded < args.pressure_factor * idle:
        warnings.append(
            f"Raw GPU speed fell from {idle:.2f} to {loaded:.2f} TFLOPS once the model "
            f"was training: memory pressure is slowing the whole card."
        )

    # Without a memory probe, a spill still shows up as time far beyond the token count.
    if ran:
        def work(tier):
            return tier["tokens"] * tier["batch"]
        reference = min(ran.values(), key=work)
        for name, tier in ran.items():
            expected = reference["seconds"] * work(tier) / work(reference)
            if tier["seconds"] > args.slow_factor * expected:
                warnings.append(
                    f"Tier {name} takes {tier['seconds'] / expected:.1f}x longer than its "
                    f"token count predicts, a sign of memory spill."
                )
                flagged.add(name)

    trainer_result = report.get("trainer") or {}
    round_trip = trainer_result.get("round_trip_seconds") or 0.0
    checkpoint = trainer_result.get("checkpoint_seconds") or 0.0

    def wave_hours(weights):
        micro = sum(weights[name] * ran[name]["seconds"] for name in weights)
        step = cfg.accumulation_steps * micro + round_trip
        saves = cfg.wave_steps / cfg.checkpoint_every * checkpoint
        return step, (cfg.wave_steps * step + saves) / 3600

    estimates = {}
    configured = [name for name in mix if mix[name] > 0]
    if all(name in ran for name in configured):
        estimates["configured_mix"] = dict(zip(("step_seconds", "wave_hours"),
                                               wave_hours({n: mix[n] for n in configured})))

    if not tiers and trainer_result.get("ok"):
        # Trainer stage only: use the micro-step time it measured with its own mix.
        step = cfg.accumulation_steps * trainer_result["micro_seconds"] + round_trip
        saves = cfg.wave_steps / cfg.checkpoint_every * checkpoint
        estimates["trainer_mix"] = {"step_seconds": step,
                                    "wave_hours": (cfg.wave_steps * step + saves) / 3600}

    usable = [name for name in ran if name not in flagged]
    recommended = normalise(mix, usable) if usable else {}
    if usable:
        estimates["recommended_mix"] = dict(zip(("step_seconds", "wave_hours"),
                                                wave_hours(recommended)))
        smallest = min(usable, key=lambda name: ran[name]["tokens"])
        estimates["smallest_tier_only"] = dict(zip(("step_seconds", "wave_hours"),
                                                   wave_hours({smallest: 1.0})))

    if args.max_wave_hours and "recommended_mix" in estimates:
        hours = estimates["recommended_mix"]["wave_hours"]
        if hours > args.max_wave_hours:
            warnings.append(
                f"A wave takes {hours:.0f} h with the recommended mix, over your "
                f"{args.max_wave_hours:g} h target. Shift weight to smaller tiers, lower "
                f"accumulation_steps, or shorten the wave."
            )

    if trainer_result and not trainer_result.get("ok"):
        warnings.append(f"Trainer steps failed: {trainer_result.get('error', 'unknown')}")
        warnings.append("The wave estimates below come from the timing runs only and do not "
                        "include the optimiser. Fix the failure and measure again before "
                        "relying on them.")
    inference = report.get("inference")
    if inference and not inference["ok"]:
        warnings.append(f"Full-frame inference failed: {inference.get('error', 'unknown')}")

    report.update(warnings=warnings, notes=notes, estimates=estimates,
                  recommended_mix=recommended,
                  mix_changed=bool(flagged & set(configured)))
    return report


def memory_text(memory):
    if not memory:
        return "n/a"
    shared = "" if memory["shared_gb"] is None else f" + {memory['shared_gb']:.1f} shared"
    return f"{memory['dedicated_gb']:.1f} GB{shared}"


def print_report(report, args, cfg):
    line = "-" * 72
    print(f"\n{line}\nSCOTGEN MEASUREMENT REPORT\n{line}")
    model = report["model"]
    print(f"Model {model['version']} | {model['parameters']:,} parameters | "
          f"fingerprint {model['fingerprint']}")
    print(f"Device {report['device']} | PyTorch {report['torch']} | "
          f"memory probe: {report['memory_probe']}")
    profile = report["profile"]
    print(f"Profile: optimiser on {profile['optimizer_device']} | {profile['precision']} | "
          f"checkpointing {profile['checkpointing']} | "
          f"batch budget {profile['batch_tokens'] or 'one crop'} tokens")
    if report["memory_baseline"]:
        print(f"GPU memory before loading the model: {memory_text(report['memory_baseline'])}")
    if report.get("memory_after_load"):
        print(f"GPU memory after loading the model:  {memory_text(report['memory_after_load'])}")

    speed = report.get("device_speed") or {}
    if speed.get("idle_tflops"):
        text = f"\nRaw GPU speed (matrix multiply): {speed['idle_tflops']:.2f} TFLOPS idle"
        if speed.get("loaded_tflops"):
            text += f", {speed['loaded_tflops']:.2f} TFLOPS with the model loaded and trained"
        print(text)
        inference_speed = (report.get("inference") or {}).get("tflops")
        if inference_speed:
            print(f"Model forward pass runs at about {inference_speed:.2f} TFLOPS "
                  f"({inference_speed / speed['idle_tflops']:.0%} of the raw speed)")

    if report["tiers"]:
        print(f"\nTraining micro-batch (forward + backward), {args.steps} timed runs each")
        print(f"{'tier':<6}{'latent':>8}{'tokens':>8}{'batch':>7}{'seconds':>10}{'range':>16}"
              f"{'GPU memory in use':>22}")
    for name, tier in report["tiers"].items():
        if tier["ok"]:
            spread = f"{tier['fastest']:.2f}-{tier['slowest']:.2f}"
            print(f"{name:<6}{tier['latent']:>8}{tier['tokens']:>8}{tier['batch']:>7}"
                  f"{tier['seconds']:>10.2f}"
                  f"{spread:>16}{memory_text(tier['memory']):>22}")
        else:
            print(f"{name:<6}{tier['latent']:>8}{tier['tokens']:>8}{tier['batch']:>7}"
                  f"{'FAILED':>10}")

    inference = report.get("inference")
    if inference and inference["ok"]:
        once = inference["seconds"] * args.sampling_steps
        extra = f" with {inference['references']} references" if inference.get("references") else ""
        print(f"\nInference at latent {inference['latent']}{extra}: {inference['seconds']:.2f} s per pass "
              f"| {args.sampling_steps} steps = {once / 60:.1f} min, "
              f"{2 * once / 60:.1f} min with guidance (2 passes per step) "
              f"| peak {memory_text(inference['memory'])}")

    result = report.get("trainer")
    if result and result["ok"]:
        print(f"\nTrainer: {result['steps']} optimiser steps x {result['accumulation']} "
              f"micro-batches ({result['samples_per_step']:.0f} samples per step)")
        print(f"  optimiser step      {result['step_seconds']:.2f} s")
        print(f"  optimiser + EMA     {result['round_trip_seconds']:.2f} s "
              f"(gradients to CPU {result['grad_to_cpu_seconds']:.2f}, AdamW "
              f"{result['adamw_seconds']:.2f}, weights to GPU "
              f"{result['weights_to_gpu_seconds']:.2f}, rest is EMA)")
        if result["checkpoint_seconds"] is not None:
            print(f"  checkpoint write    {result['checkpoint_seconds']:.1f} s")
        print(f"  peak memory         {memory_text(result['memory'])}")

    labels = {"configured_mix": "configured mix", "recommended_mix": "recommended mix",
              "smallest_tier_only": "smallest tier only",
              "trainer_mix": "mix used by trainer"}
    if report["estimates"]:
        print(f"\nEstimates for a {cfg.wave_steps}-step wave, accumulation "
              f"{cfg.accumulation_steps}")
        for key, estimate in report["estimates"].items():
            print(f"  {labels[key]:<20}{estimate['step_seconds'] / 60:>7.1f} min per step"
                  f"{estimate['wave_hours']:>9.1f} h per wave")

    print("\nCrop mix")
    print("  configured:  " + ", ".join(f"{n} {w:.0%}" for n, w in report["mix"].items()))
    if report["recommended_mix"]:
        verdict = "CHANGE TO" if report["mix_changed"] else "keep"
        print(f"  {verdict}:  ".rjust(15) + ", ".join(
            f"{n} {w:.0%}" for n, w in report["recommended_mix"].items()))

    for note in report.get("notes", []):
        print(f"\nNote: {note}")
    if report["warnings"]:
        print("\nWarnings")
        for warning in report["warnings"]:
            print(f"  ! {warning}")
    else:
        print("\nNo warnings: everything that ran stayed inside its limits.")
    if not report["memory_probe_available"]:
        print("  (GPU memory could not be read automatically. Watch Task Manager > "
              "Performance > GPU: 'Shared GPU memory' rising means a tier does not fit.)")
    print(line)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Measure ScotGen speed and memory on this machine.")
    parser.add_argument("--config", help="hardware profile, e.g. configs/a40.yaml")
    parser.add_argument("--model", help="model size, e.g. configs/models/scotgen_s.yaml")
    parser.add_argument("--references", type=int, default=0,
                        help="reference images per sample, to time multi-reference work")
    parser.add_argument("--reference-size", type=int, default=16,
                        help="latent size of each reference (32 = a 512 px image)")
    parser.add_argument("--device", default=None, help="override the profile's device")
    parser.add_argument("--model-kwargs", default="{}", help="JSON overrides for ScotGen(...)")
    parser.add_argument("--tiers", help="name:latent_size[:mix weight], comma separated; "
                                        "overrides the profile's crop tiers")
    parser.add_argument("--cooldown", type=float, default=0.0,
                        help="seconds to rest the card between stages")
    parser.add_argument("--mix", help="name:weight, comma separated; overrides weights in --tiers")
    parser.add_argument("--only", choices=["bench", "trainer"], help="run one stage only")
    parser.add_argument("--steps", type=int, default=3, help="timed micro-steps per tier")
    parser.add_argument("--warmup", type=int, default=1, help="untimed micro-steps per tier")
    parser.add_argument("--text-tokens", type=int, default=128, help="caption length in tokens")
    parser.add_argument("--trainer-steps", type=int, default=2, help="optimiser steps to run")
    parser.add_argument("--trainer-accumulation", type=int, help="override accumulation for the trainer stage")
    parser.add_argument("--inference-latent", type=int, help="latent size for the inference pass (default: largest tier)")
    parser.add_argument("--sampling-steps", type=int, default=28, help="steps assumed for the generation estimate")
    parser.add_argument("--vram-gb", type=float, default=None,
                        help="card VRAM; read from the card on NVIDIA, 0 to skip the check")
    parser.add_argument("--vram-limit", type=float, default=0.92, help="fraction of VRAM treated as full")
    parser.add_argument("--spill-gb", type=float, default=0.3, help="shared-memory growth that counts as a spill")
    parser.add_argument("--matmul-size", type=int, default=4096, help="matrix size for the raw speed test, 0 to skip")
    parser.add_argument("--pressure-factor", type=float, default=0.6, help="raw-speed drop under load that counts as memory pressure")
    parser.add_argument("--slow-factor", type=float, default=2.5, help="slowdown vs token scaling that counts as a spill")
    parser.add_argument("--max-wave-hours", type=float, help="warn if a wave would take longer")
    parser.add_argument("--out", default="runs/measurements", help="folder for the JSON report")
    args = parser.parse_args()

    cfg = trainer.load_config(args.config) if args.config else trainer.TrainConfig()
    if args.model:
        trainer.load_model_file(cfg, args.model)
    if args.device:
        cfg.device = args.device
    cfg.model_kwargs = {**cfg.model_kwargs, **json.loads(args.model_kwargs)}
    bench_cfg = dataclasses.replace(cfg, caption_dropout=0.0)     # steady timings

    if args.tiers:
        tiers, mix = parse_tiers(args.tiers)
    else:
        tiers = dict(cfg.crop_tiers)
        mix = normalise({name: cfg.crop_mix.get(name, 0.0) for name in tiers}, list(tiers))
    if args.mix:
        mix = parse_mix(args.mix, tiers)
    largest = max(tiers.values())

    device = get_device(cfg.device)
    probe = make_probe(device)
    if args.vram_gb is None:
        args.vram_gb = (torch.cuda.get_device_properties(0).total_memory / GIB
                        if device.type == "cuda" else 0)

    def rest():
        if args.cooldown:
            print(f"Resting the card for {args.cooldown:g} s...", flush=True)
            time.sleep(args.cooldown)

    device_speed = {}
    if args.matmul_size:
        print("Timing raw GPU speed...", flush=True)
        if device.type == "cuda":                 # same fast-math setting training uses
            torch.backends.cuda.matmul.allow_tf32 = True
        device_speed["idle_tflops"] = matmul_tflops(cfg, device, args.matmul_size)

    bench = args.only != "trainer"
    model = trainer.build_model(cfg, device) if bench else ScotGen(**cfg.model_kwargs)
    patch = model.config["patch_size"]
    for name, size in tiers.items():
        if size % patch:
            raise ValueError(f"tier {name}: latent size {size} is not a multiple of {patch}")

    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "card": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "card_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "profile": {"config": args.config,
                    "optimizer_device": cfg.optimizer_device,
                    "precision": cfg.precision,
                    "checkpointing": trainer.checkpointing_label(cfg),
                    "batch_tokens": cfg.batch_tokens},
        "platform": platform.platform(),
        "memory_probe": probe.name if probe.available else "unavailable",
        "memory_probe_available": probe.available,
        "memory_baseline": None if probe.baseline is None else
        {"dedicated_gb": probe.baseline[0], "shared_gb": probe.baseline[1]},
        "model": {**model.config,
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "fingerprint": architecture_fingerprint(model)},
        "settings": {"accumulation_steps": cfg.accumulation_steps,
                     "wave_steps": cfg.wave_steps,
                     "checkpoint_every": cfg.checkpoint_every,
                     "text_tokens": args.text_tokens},
        "mix": mix,
        "tiers": {},
        "device_speed": device_speed,
    }

    if bench:
        probe.reset()
        report["memory_after_load"] = probe.peak()
        source = trainer.make_synthetic_source(cfg, args.text_tokens, tiers, mix,
                                               args.references, args.reference_size)

        for name, size in sorted(tiers.items(), key=lambda item: item[1]):
            print(f"Timing tier {name} (latent {size})...", flush=True)
            report["tiers"][name] = measure_tier(
                model, source, size, bench_cfg, device, probe, args.steps, args.warmup
            )
            rest()

        size = args.inference_latent or largest
        print(f"Timing inference (latent {size})...", flush=True)
        report["inference"] = measure_inference(
            model, size, args.text_tokens, cfg, device, probe,
            args.references, args.reference_size,
        )
        if args.matmul_size:
            device_speed["loaded_tflops"] = matmul_tflops(cfg, device, args.matmul_size)
        del source

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if args.only != "bench":
        # Skip tiers that already failed, so the trainer stage can still finish.
        failed = {name for name, tier in report["tiers"].items() if not tier["ok"]}
        usable = [name for name in tiers if name not in failed and mix[name] > 0]
        trainer_mix = normalise(mix, usable or list(tiers))
        trainer_cfg = cfg if not args.trainer_accumulation else dataclasses.replace(
            cfg, accumulation_steps=args.trainer_accumulation
        )
        folder = Path(args.out) / "_trainer_scratch"
        shutil.rmtree(folder, ignore_errors=True)
        rest()
        print(f"Running {args.trainer_steps} trainer steps...", flush=True)
        report["trainer"] = run_trainer(
            trainer_cfg, tiers, trainer_mix, args.text_tokens,
            args.trainer_steps, probe, folder, args.references, args.reference_size,
        )
        shutil.rmtree(folder, ignore_errors=True)      # the checkpoint is several GB

    probe.stop()
    analyse(report, args, cfg)
    print_report(report, args, cfg)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"measure_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"Report saved to {path}")

    reporter = Reporter.from_env()
    if reporter.enabled:
        try:
            reporter._call("POST", "/measurements", report)
            print(f"Report uploaded to {reporter.url}")
        except OSError as error:
            print(f"Could not upload the report to the lab API ({error}).")


if __name__ == "__main__":
    main()
