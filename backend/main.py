
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException

from training_service import TrainingRequest, training
from diary_service import router as diary_router
from inference_service import router as inference_router

app = FastAPI(
    title="ScotGen Pro",
    version="0.1.0",
    description="ScotGen model training and research workspace",
)

app.include_router(diary_router)
app.include_router(inference_router)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "configs"
STORAGE_DIR = BASE_DIR.parent / "storage"

MODEL_NAMES = {
    "scotgen_s": "ScotGen-S",
    "scotgen_l": "ScotGen-L",
}

PARAMETER_ESTIMATES = {
    "scotgen_s": 600_000_000,
    "scotgen_l": 2_100_000_000,
}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def get_models():
    models = []

    for model_id, name in MODEL_NAMES.items():
        path = CONFIG_DIR / "models" / f"{model_id}.yaml"

        if not path.exists():
            continue

        config = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )

        models.append({
            "id": model_id,
            "name": name,
            "architecture": "MMDiT",
            "estimated_parameters": PARAMETER_ESTIMATES[model_id],
            "config": config,
        })

    return models


@app.get("/models/{model_id}")
def get_model(model_id: str):
    for model in get_models():
        if model["id"] == model_id:
            return model

    raise HTTPException(
        404, "Model configuration not found"
    )


@app.get("/hardware/profiles")
def get_hardware_profiles():
    profiles = []

    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        config = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )

        profiles.append({
            "id": path.stem,
            "config": config,
        })

    return profiles


@app.get("/datasets")
def get_datasets():
    directory = STORAGE_DIR / "datasets"
    directory.mkdir(parents=True, exist_ok=True)

    datasets = []

    for folder in sorted(directory.iterdir()):
        if not folder.is_dir():
            continue

        manifest = folder / "manifest.json"

        datasets.append({
            "name": folder.name,
            "path": str(folder.resolve()),
            "manifest_present": manifest.is_file(),
        })

    return datasets


@app.get("/training/status")
def training_status():
    return training.status()


@app.post("/training/start")
def start_training(request: TrainingRequest):
    return training.start(request)


@app.post("/training/stop")
def stop_training():
    return training.stop()


@app.post("/training/resume/{run_id}")
def resume_training(run_id: str):
    return training.resume(run_id)


@app.get("/training/metrics")
def training_metrics():
    return training.metrics()[-2000:]


@app.get("/training/logs")
def training_logs():
    return training.logs()


@app.get("/training/runs")
def training_runs():
    return training.history()
