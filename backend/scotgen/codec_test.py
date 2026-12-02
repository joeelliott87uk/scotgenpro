"""
Codec round-trip test: how well, how fast and in how much memory does the
frozen codec turn real photos into latents and back?

Reads test photos from R2 (media bucket, <prefix>/codec-test/) or a local
folder, encodes and decodes each one, and reports:
  * quality: PSNR, mean error, and how much fine detail survives
  * cost: seconds and peak GPU memory to encode and to decode
  * the latent's shape and per-channel statistics (needed to normalise it)
  * the codec's licence as stated on its model page

Side-by-side crops go to R2 next to the photos, and the report is sent to the
lab so it shows on the dashboard.

Run on a GPU machine:
    python -m scotgen.codec_test
    python -m scotgen.codec_test --images ./photos --max-side 4096
"""

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scotgen.report import Reporter
from scotgen.storage import r2_client

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")


# ============================================================
# CODEC
# ============================================================

class KVAECodec:
    """KVAE-3D used on single images: one frame in, one latent frame out."""

    def __init__(self, repo, code_dir, device, dtype=torch.bfloat16):
        sys.path.insert(0, str(code_dir))
        from kvae import KVAEVideo

        self.repo = repo
        self.device, self.dtype = device, dtype
        self.model = KVAEVideo.from_pretrained(repo).eval().to(device=device, dtype=dtype)
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.config = self.model.config

    @torch.no_grad()
    def encode(self, image):
        """[B, 3, H, W] in -1..1  ->  latent [B, C, h, w] (float32, on the CPU)."""
        frames = image.to(device=self.device, dtype=self.dtype).unsqueeze(2)
        latent = self.model.encode(frames).latent_dist.mode()
        return latent.squeeze(2).float().cpu()

    @torch.no_grad()
    def decode(self, latent):
        frames = latent.to(device=self.device, dtype=self.dtype).unsqueeze(2)
        return self.model.decode(frames).squeeze(2).clip(-1, 1).float().cpu()


def codec_licence(repo):
    """What the model page says about licensing. Never guessed."""
    try:
        from huggingface_hub import model_info
        info = model_info(repo)
        card = info.card_data.to_dict() if info.card_data else {}
        licence = card.get("license") or next(
            (tag.split(":", 1)[1] for tag in (info.tags or []) if tag.startswith("license:")), None)
        return licence or "not stated on the model page"
    except Exception as error:
        return f"could not be read ({type(error).__name__})"


# ============================================================
# TILING (only used if a whole frame does not fit in memory)
# ============================================================

def positions(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    return starts + [length - tile]


def feather(size, overlap, soft_start, soft_end):
    """1-D blend weights: ramps over `overlap` at edges shared with a neighbour."""
    weights = torch.ones(size)
    if overlap > 0:
        ramp = torch.linspace(0.0, 1.0, overlap + 2)[1:-1]
        if soft_start:
            weights[:overlap] = ramp
        if soft_end:
            weights[-overlap:] = ramp.flip(0)
    return weights


def tiled(function, x, tile, overlap, scale):
    """
    Apply `function` to overlapping tiles of x [B, C, H, W] and blend them.
    `scale` is output size / input size (1/16 to encode, 16 to decode).
    """
    _, _, height, width = x.shape
    tops = positions(height, tile, tile - overlap)
    lefts = positions(width, tile, tile - overlap)
    out = weight = None
    for top in tops:
        for left in lefts:
            piece = function(x[:, :, top:top + tile, left:left + tile])
            ph, pw = piece.shape[-2:]
            if out is None:
                out = torch.zeros(piece.shape[0], piece.shape[1],
                                  round(height * scale), round(width * scale))
                weight = torch.zeros(1, 1, *out.shape[-2:])
            soft = round(overlap * scale)
            mask = (feather(ph, soft, top > 0, top + tile < height)[:, None]
                    * feather(pw, soft, left > 0, left + tile < width)[None, :])
            y, x0 = round(top * scale), round(left * scale)
            out[:, :, y:y + ph, x0:x0 + pw] += piece * mask
            weight[:, :, y:y + ph, x0:x0 + pw] += mask
    return out / weight


# "This frame is too large to process in one piece": out of GPU memory, or the
# codec's own size limit (KVAE refuses a single frame above about 2 billion
# values in one layer, which a whole 4K photo exceeds).
TOO_LARGE = (torch.cuda.OutOfMemoryError, AssertionError)


def run(function, x, scale, tile_sizes, overlap):
    """Whole frame if the codec can take it; otherwise the largest tile size that works."""
    try:
        return function(x), None
    except TOO_LARGE:
        torch.cuda.empty_cache()
    for tile in tile_sizes:
        size = tile if scale < 1 else round(tile / scale)       # tile measured on the input
        try:
            return tiled(function, x, size, round(overlap if scale < 1 else overlap / scale),
                         scale), tile
        except TOO_LARGE:
            torch.cuda.empty_cache()
    raise RuntimeError("The codec could not process the photo even in the smallest tiles.")


# ============================================================
# IMAGES AND METRICS
# ============================================================

def load_image(data, max_side, multiple):
    """bytes -> [1, 3, H, W] in -1..1, cropped so both sides divide by `multiple`."""
    from PIL import Image
    import numpy as np

    Image.MAX_IMAGE_PIXELS = None
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if max_side and max(image.size) > max_side:
        ratio = max_side / max(image.size)
        image = image.resize((round(image.width * ratio), round(image.height * ratio)),
                             Image.LANCZOS)
    width, height = (image.width // multiple) * multiple, (image.height // multiple) * multiple
    left, top = (image.width - width) // 2, (image.height - height) // 2
    image = image.crop((left, top, left + width, top + height))
    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1.0
    return tensor.unsqueeze(0)


def to_png(tensor):
    from PIL import Image
    pixels = ((tensor[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def detail(image):
    """Variance of the Laplacian of the grey image: a simple measure of fine detail."""
    grey = image.mean(dim=1, keepdim=True)
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])[None, None]
    return F.conv2d(grey, kernel).var().item()


def compare(original, rebuilt):
    error = (original - rebuilt)
    mse = error.square().mean().item()
    return {
        "psnr": 10 * torch.log10(torch.tensor(4.0 / max(mse, 1e-12))).item(),   # range -1..1
        "mean_error": error.abs().mean().item() / 2,                            # as a share of 0..1
        "detail_kept": detail(rebuilt) / max(detail(original), 1e-12),
    }


def centre_crop(tensor, size):
    _, _, height, width = tensor.shape
    size = min(size, height, width)
    top, left = (height - size) // 2, (width - size) // 2
    return tensor[:, :, top:top + size, left:left + size]


def peak_gb(device):
    return torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else None


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def timed(device, function):
    reset_peak(device)
    start = time.perf_counter()
    result = function()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return result, time.perf_counter() - start, peak_gb(device)


# ============================================================
# THE TEST
# ============================================================

def test_codec(codec, photos, device, max_side=4096, crop=1024, patch=2,
               tile_sizes=(2048, 1536, 1024, 512), overlap=256, save=None):
    """
    photos: list of (name, bytes). save(name, png_bytes) stores a result image
    and returns where it went. Returns the report's `images` and `latent_stats`.
    """
    results, sums, squares, count = [], None, None, 0
    compression = None

    for name, data in photos:
        entry = {"name": name}
        try:
            image = load_image(data, max_side, multiple=16)
            _, _, height, width = image.shape

            (latent, encode_tile), encode_s, encode_gb = timed(
                device, lambda: run(codec.encode, image, 1 / 16, tile_sizes, overlap))
            compression = height // latent.shape[-2]
            (rebuilt, decode_tile), decode_s, decode_gb = timed(
                device, lambda: run(codec.decode, latent, compression, tile_sizes, overlap))

            channel_axes = (0, 2, 3)
            sums = latent.sum(channel_axes) if sums is None else sums + latent.sum(channel_axes)
            squares = (latent.square().sum(channel_axes) if squares is None
                       else squares + latent.square().sum(channel_axes))
            count += latent.shape[0] * latent.shape[2] * latent.shape[3]

            # Where tiles were blended, is the error any worse than elsewhere?
            seam = None
            if decode_tile or encode_tile:
                tile = decode_tile or encode_tile
                error = (image - rebuilt).abs().mean(dim=1)[0]
                lines = torch.zeros(error.shape, dtype=torch.bool)
                step = tile - overlap
                for edge in range(step, max(height, width), step):
                    if edge < height:
                        lines[max(edge - 8, 0):edge + overlap + 8, :] = True
                    if edge < width:
                        lines[:, max(edge - 8, 0):edge + overlap + 8] = True
                if lines.any() and (~lines).any():
                    seam = (error[lines].mean() / error[~lines].mean().clamp(min=1e-9)).item()

            entry.update(
                ok=True, width=width, height=height, seam_error_ratio=seam,
                latent=list(latent.shape[1:]),
                tokens=(latent.shape[-2] // patch) * (latent.shape[-1] // patch),
                encode_seconds=encode_s, decode_seconds=decode_s,
                encode_gb=encode_gb, decode_gb=decode_gb,
                encode_tile=encode_tile, decode_tile=decode_tile,
                **compare(image, rebuilt),
            )
            if save is not None:
                stem = Path(name).stem
                entry["files"] = {
                    "original_crop": save(f"{stem}_original.png", to_png(centre_crop(image, crop))),
                    "rebuilt_crop": save(f"{stem}_rebuilt.png", to_png(centre_crop(rebuilt, crop))),
                    # The whole copy too, so it can be downloaded and set beside the original at full size.
                    "rebuilt": save(f"{stem}_rebuilt_whole.png", to_png(rebuilt)),
                }
            print(f"{name}: {width}x{height} -> latent {tuple(latent.shape[1:])} | "
                  f"PSNR {entry['psnr']:.2f} dB | detail kept {entry['detail_kept']:.0%} | "
                  f"encode {encode_s:.1f}s, decode {decode_s:.1f}s", flush=True)
        except Exception as error:      # one bad photo must not end the test
            entry.update(ok=False, error=f"{type(error).__name__}: {error}"[:300])
            print(f"{name}: failed ({entry['error']})", flush=True)
        results.append(entry)

    stats = None
    if count:
        mean = sums / count
        std = (squares / count - mean.square()).clamp(min=0).sqrt()
        stats = {"channels": len(mean), "compression": compression,
                 "mean": [round(v, 4) for v in mean.tolist()],
                 "std": [round(v, 4) for v in std.tolist()]}
    return results, stats


def summarise(images):
    good = [image for image in images if image.get("ok")]
    if not good:
        return None

    def average(key):
        values = [image[key] for image in good if image.get(key) is not None]
        return sum(values) / len(values) if values else None

    return {
        "photos": len(good), "failed": len(images) - len(good),
        "psnr": average("psnr"), "detail_kept": average("detail_kept"),
        "encode_seconds": average("encode_seconds"), "decode_seconds": average("decode_seconds"),
        "peak_gb": max((max(image.get("encode_gb") or 0, image.get("decode_gb") or 0)
                        for image in good), default=None),
        "tiled": any(image.get("encode_tile") or image.get("decode_tile") for image in good),
        "tile": next((image.get("encode_tile") or image.get("decode_tile") for image in good
                      if image.get("encode_tile") or image.get("decode_tile")), None),
        "seam_error_ratio": average("seam_error_ratio"),
    }


# ============================================================
# COMMAND LINE
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Round-trip test of the frozen codec.")
    parser.add_argument("--repo", default="kandinskylab/KVAE-3D-2.0-t4s16")
    parser.add_argument("--code", default=os.environ.get("KVAE_CODE", "/workspace/kvae"),
                        help="folder holding a clone of github.com/kandinskylab/kvae")
    parser.add_argument("--images", help="local folder of test photos (default: read from R2)")
    parser.add_argument("--max-side", type=int, default=4096,
                        help="photos larger than this are scaled down first")
    parser.add_argument("--limit", type=int, default=12, help="most photos to test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    client = r2_client()
    bucket = os.environ.get("R2_BUCKET_MEDIA")
    prefix = os.environ.get("R2_PREFIX", "scotgen").strip("/")
    folder = f"{prefix}/codec-test/"

    # ---- find the photos ----
    photos = []
    from_lab = []
    if not args.images and client and bucket:
        # The lab names a few Data Hearth photos: the owner's own choice, or a spread across the groups.
        try:
            from scotgen.report import patiently
            lab = Reporter.from_env()
            if lab.enabled:
                from_lab = patiently(lambda: lab._call("GET", "/data/codec-test/next", None)) or []
        except Exception as error:
            print(f"Could not ask the lab which photos to use ({error}); looking in the test folder.")
    if from_lab:
        for item in from_lab[:args.limit]:
            try:
                photos.append((item["name"], client.get_object(Bucket=bucket, Key=item["key"])["Body"].read()))
            except Exception as error:
                print(f"{item['name']}: could not be fetched ({error})")
        print(f"Testing {len(photos)} photos from Data Hearth.", flush=True)
    elif args.images:
        for path in sorted(Path(args.images).iterdir()):
            if path.suffix.lower() in IMAGE_TYPES:
                photos.append((path.name, path.read_bytes()))
    elif client and bucket:
        listing = client.list_objects_v2(Bucket=bucket, Prefix=folder).get("Contents", [])
        keys = [item["Key"] for item in listing
                if item["Key"].lower().endswith(IMAGE_TYPES) and "/results/" not in item["Key"]]
        for key in sorted(keys)[:args.limit]:
            body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
            photos.append((key.rsplit("/", 1)[-1], body))
    photos = photos[:args.limit]

    report = {
        "kind": "codec",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "codec": {"repo": args.repo},
        "photo_folder": "Data Hearth" if from_lab else (f"{bucket}/{folder}" if not args.images else args.images),
    }
    reporter = Reporter.from_env()

    def finish(code):
        path = Path("runs/measurements") / f"codec_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2))
        print(f"Report saved to {path}")
        if reporter.enabled:
            try:
                reporter._call("POST", "/measurements", report)
                print(f"Report uploaded to {reporter.url}")
            except OSError as error:
                print(f"Could not upload the report to the lab ({error}).")
        raise SystemExit(code)

    if not photos:
        report["error"] = (f"No test photos found. Put a few 4K photos in the folder "
                           f"'{folder}' of the bucket '{bucket}', then run the test again.")
        print(report["error"])
        finish(2)

    # ---- load the codec ----
    device = torch.device(args.device)
    report["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    report["codec"]["licence"] = codec_licence(args.repo)
    print(f"Loading {args.repo} (licence on its page: {report['codec']['licence']})...", flush=True)
    codec = KVAECodec(args.repo, args.code, device)
    report["codec"].update(parameters=codec.parameters, config=codec.config)

    # ---- where result images go ----
    stamp = time.strftime("%Y%m%d_%H%M%S")

    def save(name, png):
        if not (client and bucket):
            target = Path("runs/measurements") / f"codec_{stamp}" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(png)
            return {"local": str(target)}
        key = f"{folder}results/{stamp}/{name}"
        client.put_object(Bucket=bucket, Key=key, Body=png, ContentType="image/png")
        return {"bucket": "media", "key": key}

    images, stats = test_codec(codec, photos, device, max_side=args.max_side, save=save)
    report.update(images=images, latent_stats=stats, summary=summarise(images))

    summary = report["summary"]
    if summary:
        print(f"\n{summary['photos']} photos | PSNR {summary['psnr']:.2f} dB | "
              f"detail kept {summary['detail_kept']:.0%} | encode {summary['encode_seconds']:.1f}s | "
              f"decode {summary['decode_seconds']:.1f}s | peak {summary['peak_gb'] or 0:.1f} GB | "
              + (f"tiles of {summary['tile']} px, error at joins "
                 f"{summary['seam_error_ratio'] or 0:.2f}x the rest"
                 if summary["tiled"] else "whole frame"))
        print(f"Latent: {stats['channels']} channels at {stats['compression']}x compression")
    finish(0 if summary else 1)


if __name__ == "__main__":
    main()
