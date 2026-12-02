
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing import Literal

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR.parent / "storage" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


class TrainingRequest(BaseModel):
    model: Literal["scotgen_s", "scotgen_l"]
    device: Literal["cuda", "cpu"] = "cuda"
    dataset: str
    steps: int = Field(default=10000, ge=1)
    learningRate: float = Field(
        default=0.0001, ge=0.000001, le=0.01
    )
    accumulation: int = Field(default=4, ge=1, le=256)
    precision: Literal["bf16", "fp32"] = "bf16"
    optimizer: Literal["gpu", "cpu"] = "gpu"


class TrainingService:

    def __init__(self):
        self.process = None
        self.run_dir = None
        self.run_id = None
        self.lock = threading.RLock()
        self.stopped = False

    @property
    def enabled(self):
        return os.getenv("SCOTGEN_ENABLE_TRAINING") == "1"

    def validate(self, request):
        dataset = Path(request.dataset).expanduser().resolve()

        if not dataset.is_dir():
            raise HTTPException(
                400, "Dataset directory does not exist."
            )

        manifest_path = dataset / "manifest.json"

        if not manifest_path.is_file():
            raise HTTPException(
                400, "Prepared dataset requires manifest.json."
            )

        try:
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        except (ValueError, OSError):
            raise HTTPException(
                400, "Dataset manifest could not be read."
            )

        if manifest.get("format") != 2:
            raise HTTPException(
                400, "Unsupported dataset format."
            )

        if not manifest.get("photos"):
            raise HTTPException(
                400, "Dataset contains no prepared photos."
            )

        statistics = manifest.get("latent_statistics")

        if not statistics or not all(
            key in statistics for key in ("mean", "std")
        ):
            raise HTTPException(
                400, "Dataset is missing latent statistics."
            )

        if request.device == "cpu":
            if request.precision != "fp32":
                raise HTTPException(
                    400, "CPU training requires FP32."
                )

            if request.optimizer != "cpu":
                raise HTTPException(
                    400, "CPU training requires CPU optimiser."
                )

        return dataset

    def launch(self, folder):
        log_path = folder / "training.log"

        with log_path.open("a", encoding="utf-8") as log:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(BASE_DIR / "training_worker.py"),
                    "--job",
                    str(folder / "job.json"),
                ],
                cwd=str(BASE_DIR),
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        self.run_dir = folder
        self.run_id = folder.name
        self.stopped = False

    def start(self, request):
        with self.lock:
            if not self.enabled:
                raise HTTPException(
                    403,
                    "Training is disabled on this host.",
                )

            if self.process and self.process.poll() is None:
                raise HTTPException(
                    409, "A training session is already running."
                )

            dataset = self.validate(request)

            run_id = uuid4().hex[:12]
            folder = RUNS_DIR / run_id
            folder.mkdir(parents=True)

            job = request.model_dump()
            job["dataset"] = str(dataset)
            job["run_dir"] = str(folder)

            (folder / "job.json").write_text(
                json.dumps(job, indent=2),
                encoding="utf-8",
            )

            self.launch(folder)

            return self.status()

    def stop(self):
        with self.lock:
            if not self.process or self.process.poll() is not None:
                raise HTTPException(
                    409, "No active training session."
                )

            self.process.terminate()
            self.stopped = True

            return {
                "status": "stopping",
                "run_id": self.run_id,
            }

    def resume(self, run_id):
        with self.lock:
            if not self.enabled:
                raise HTTPException(
                    403, "Training is disabled on this host."
                )

            if self.process and self.process.poll() is None:
                raise HTTPException(
                    409, "A training session is already running."
                )

            if not run_id.isalnum() or len(run_id) != 12:
                raise HTTPException(400, "Invalid run ID.")

            folder = RUNS_DIR / run_id

            if not (folder / "job.json").is_file():
                raise HTTPException(404, "Run not found.")

            checkpoints = list(
                (folder / "checkpoints").glob("step_*.pt")
            )

            if not checkpoints:
                raise HTTPException(
                    409, "No saved checkpoint to resume."
                )

            job = json.loads(
                (folder / "job.json").read_text(
                    encoding="utf-8"
                )
            )

            self.validate(TrainingRequest(**job))
            self.launch(folder)

            return self.status()

    def metrics(self):
        if not self.run_dir:
            return []

        path = self.run_dir / "metrics.jsonl"

        if not path.exists():
            return []

        records = []

        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue

                if "step" in record and "flow_loss" in record:
                    records.append(record)

        return records

    def logs(self):
        if not self.run_dir:
            return []

        path = self.run_dir / "training.log"

        if not path.exists():
            return []

        with path.open(
            "rb"
        ) as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 65536))
            content = handle.read().decode(
                "utf-8", errors="replace"
            )

        return content.splitlines()[-200:]

    def status(self):
        with self.lock:
            status = "idle"

            if self.process:
                code = self.process.poll()

                if code is None:
                    status = (
                        "stopping" if self.stopped else "running"
                    )
                elif self.stopped:
                    status = "stopped"
                elif code == 0:
                    status = "completed"
                else:
                    status = "failed"

            records = self.metrics()
            latest = records[-1] if records else {}

            checkpoints = []

            if self.run_dir:
                checkpoints = sorted(
                    (self.run_dir / "checkpoints").glob(
                        "step_*.pt"
                    ),
                    key=lambda path: path.stat().st_mtime,
                )

            return {
                "status": status,
                "controller_connected": True,
                "execution_enabled": self.enabled,
                "run_id": self.run_id,
                "step": latest.get("step"),
                "loss": latest.get("flow_loss"),
                "validation_loss": latest.get("val_loss"),
                "step_duration": latest.get("step_s"),
                "checkpoint": (
                    checkpoints[-1].name
                    if checkpoints else None
                ),
            }

    def history(self):
        runs = []

        for folder in RUNS_DIR.iterdir():
            if not folder.is_dir():
                continue

            job_path = folder / "job.json"

            if not job_path.is_file():
                continue

            try:
                job = json.loads(
                    job_path.read_text(encoding="utf-8")
                )
            except (ValueError, OSError):
                continue

            runs.append({
                "id": folder.name,
                "model": job.get("model"),
                "steps": job.get("steps"),
                "dataset": job.get("dataset"),
                "checkpoint_available": any(
                    (folder / "checkpoints").glob("step_*.pt")
                ),
                "created": folder.stat().st_mtime,
            })

        return sorted(
            runs,
            key=lambda run: run["created"],
            reverse=True,
        )


training = TrainingService()
