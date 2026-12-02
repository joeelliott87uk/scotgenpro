
import os
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

router = APIRouter(
    prefix="/inference",
    tags=["Inference"],
)

STORAGE = Path(__file__).resolve().parent.parent / "storage"

LOCK = threading.Lock()


class InferenceRequest(BaseModel):
    checkpoint: str
    prompt: str = Field(min_length=1, max_length=4000)
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=30, ge=1, le=100)
    guidance: float = Field(default=4.0, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=4294967295)


def execution_enabled():
    return os.getenv("SCOTGEN_ENABLE_INFERENCE") == "1"


def checkpoint_paths():
    paths = []

    for directory in (
        STORAGE / "checkpoints",
        STORAGE / "runs",
    ):
        if directory.exists():
            paths.extend(directory.rglob("*.pt"))

    return sorted(
        path for path in paths
        if path.is_file()
        and path.resolve().is_relative_to(STORAGE.resolve())
    )


@router.get("/checkpoints")
def checkpoints():
    return [
        {
            "id": path.relative_to(STORAGE).as_posix(),
            "name": path.name,
            "size_gb": round(
                path.stat().st_size / 1024**3, 2
            ),
        }
        for path in checkpoint_paths()
    ]


@router.get("/status")
def status():
    return {
        "execution_enabled": execution_enabled(),
        "busy": LOCK.locked(),
        "engine": "ScotGen rectified-flow sampler",
        "text_encoder": "Qwen",
        "decoder": "KVAE",
    }


def generate_image(request):
    import gc
    import torch

    from scotgen.model import ScotGen
    from scotgen.prepare import TextEncoder, CODEC_MODEL
    from scotgen.codec_test import KVAECodec
    from scotgen.sample import (
        draw_latent,
        decode_in_tiles,
        to_jpeg,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable training or inference host is required."
        )

    available = {
        path.relative_to(STORAGE).as_posix(): path
        for path in checkpoint_paths()
    }

    checkpoint = available.get(request.checkpoint)

    if checkpoint is None:
        raise HTTPException(404, "Checkpoint not found.")

    device = torch.device("cuda")

    data = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    architecture = data.get("model_config")
    transform = data.get("latent_transform")

    if not architecture:
        raise RuntimeError(
            "Checkpoint has no model configuration."
        )

    if not transform:
        raise RuntimeError(
            "Checkpoint has no latent normalisation statistics."
        )

    ema = data.get("ema") or {}

    weights = ema.get("shadow")

    if weights is None:
        weights = data.get("model")

    if weights is None:
        raise RuntimeError(
            "Checkpoint contains no supported model weights."
        )

    model = ScotGen(**architecture)

    model.load_state_dict(weights, strict=True)

    del weights, data, ema
    gc.collect()

    token_pixels = model.token_pixels

    if (
        request.width % token_pixels
        or request.height % token_pixels
    ):
        raise HTTPException(
            400,
            f"Image dimensions must be multiples of {token_pixels}.",
        )

    model.eval()

    # Encode the prompt before loading the transformer onto the GPU.
    encoder = TextEncoder(device)

    text = encoder(request.prompt).float().unsqueeze(0)

    null_text = torch.zeros(
        1, 1, text.shape[-1],
        dtype=torch.float32,
    )

    del encoder
    gc.collect()
    torch.cuda.empty_cache()

    model.to(device)

    with torch.inference_mode():
        latent = draw_latent(
            model=model,
            text=text,
            null_text=null_text,
            rows=request.height // token_pixels,
            columns=request.width // token_pixels,
            seed=request.seed,
            device=device,
            steps=request.steps,
            guidance=request.guidance,
            autocast=lambda: torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ),
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Restore the codec's original latent units.
    mean = torch.tensor(
        transform["mean"],
        dtype=torch.float32,
    ).view(1, -1, 1, 1)

    spread = torch.tensor(
        transform["std"],
        dtype=torch.float32,
    ).view(1, -1, 1, 1)

    latent = latent * spread + mean

    codec = KVAECodec(
        CODEC_MODEL,
        os.getenv("KVAE_CODE", "/workspace/kvae"),
        device,
    )

    with torch.inference_mode():
        pixels = decode_in_tiles(codec.decode, latent)

    result = to_jpeg(pixels)

    del codec
    gc.collect()
    torch.cuda.empty_cache()

    return result


@router.post("/generate")
def generate(request: InferenceRequest):
    if not execution_enabled():
        raise HTTPException(
            403,
            "Inference execution is disabled on this host.",
        )

    if not LOCK.acquire(blocking=False):
        raise HTTPException(
            409,
            "Another inference request is running.",
        )

    try:
        image = generate_image(request)

        return Response(
            content=image,
            media_type="image/jpeg",
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            500,
            f"Inference failed: {error}",
        ) from error

    finally:
        LOCK.release()
