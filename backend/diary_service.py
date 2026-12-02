
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

router = APIRouter(prefix="/diary", tags=["Training diary"])

SAMPLES_DIR = (
    Path(__file__).resolve().parent.parent
    / "storage"
    / "samples"
)

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

MAX_SIZE = 25 * 1024 * 1024

FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}


def get_sample_folder(sample_id):
    if len(sample_id) != 32 or any(
        c not in "0123456789abcdef" for c in sample_id
    ):
        raise HTTPException(400, "Invalid sample ID.")

    folder = SAMPLES_DIR / sample_id

    if not folder.is_dir():
        raise HTTPException(404, "Sample not found.")

    return folder


@router.get("")
def list_samples():
    samples = []

    for folder in SAMPLES_DIR.iterdir():
        metadata = folder / "metadata.json"

        if not metadata.is_file():
            continue

        try:
            sample = json.loads(
                metadata.read_text(encoding="utf-8")
            )
            samples.append(sample)
        except (ValueError, OSError):
            continue

    return sorted(
        samples,
        key=lambda sample: sample["created"],
        reverse=True,
    )


@router.post("")
async def upload_sample(
    request: Request,
    name: str = "Sample",
    step: int = 0,
    prompt: str = "",
    model: str = "ScotGen",
):
    content = bytearray()

    async for chunk in request.stream():
        content.extend(chunk)

        if len(content) > MAX_SIZE:
            raise HTTPException(
                413, "Image exceeds 25 MB."
            )

    try:
        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            width, height = image.size
            image.verify()

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ):
        raise HTTPException(400, "Invalid image.")

    if image_format not in FORMATS:
        raise HTTPException(
            400, "Unsupported image format."
        )

    sample_id = uuid4().hex
    folder = SAMPLES_DIR / sample_id
    folder.mkdir()

    filename = "sample" + FORMATS[image_format]

    (folder / filename).write_bytes(content)

    metadata = {
        "id": sample_id,
        "name": Path(name).name,
        "filename": filename,
        "model": model,
        "step": max(0, step),
        "prompt": prompt,
        "width": width,
        "height": height,
        "created": datetime.now(
            timezone.utc
        ).isoformat(),
        "url": f"/api/diary/{sample_id}/image",
    }

    (folder / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return metadata


@router.get("/{sample_id}/image")
def sample_image(sample_id: str):
    folder = get_sample_folder(sample_id)

    for extension in FORMATS.values():
        path = folder / f"sample{extension}"

        if path.is_file():
            return FileResponse(path)

    raise HTTPException(404, "Image not found.")


@router.delete("/{sample_id}")
def delete_sample(sample_id: str):
    folder = get_sample_folder(sample_id)

    for extension in FORMATS.values():
        (folder / f"sample{extension}").unlink(
            missing_ok=True
        )

    (folder / "metadata.json").unlink(missing_ok=True)
    folder.rmdir()

    return {"status": "deleted"}
