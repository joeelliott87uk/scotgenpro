
import argparse
import json
from pathlib import Path

from scotgen.data import PhotoSource
from scotgen.train import (
    TrainConfig,
    load_model_file,
    model_setting,
    train,
)

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()

    job = json.loads(
        Path(args.job).read_text(encoding="utf-8")
    )

    dataset = Path(job["dataset"]).resolve()

    manifest = json.loads(
        (dataset / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    config = TrainConfig(
        device=job["device"],
        optimizer_device=job["optimizer"],
        precision=job["precision"],
        lr=job["learningRate"],
        accumulation_steps=job["accumulation"],
        run_dir=job["run_dir"],
        data_dir=str(dataset),
    )

    load_model_file(
        config,
        BASE_DIR / "configs" / "models"
        / f'{job["model"]}.yaml',
    )

    source = PhotoSource(
        manifest=manifest,
        folder=dataset,
        tiers=config.crop_tiers,
        mix=config.crop_mix,
        patch=model_setting(config, "patch_size"),
        text_dim=model_setting(config, "text_embed_dim"),
        reference_share=config.reference_share,
        reference_count=config.reference_count,
        reference_side=config.reference_side,
        short_caption_share=config.short_caption_share,
    )

    print("ScotGen training worker initialised.", flush=True)
    print(f'Model: {job["model"]}', flush=True)
    print(f"Dataset: {dataset}", flush=True)
    print(f'Device: {job["device"]}', flush=True)

    train(
        config,
        source,
        steps=job["steps"],
        resume=True,
        external=False,
        diary=None,
    )

    print("Training session completed.", flush=True)


if __name__ == "__main__":
    main()
