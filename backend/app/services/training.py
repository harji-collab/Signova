"""Training job orchestration. Training runs in a separate Python process (never inside the
API process) so the server stays responsive and a crash cannot take it down. Exactly one job
runs at a time. Nothing is deployed automatically: a finished job registers a *candidate*.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from ml.datasets.store import DatasetError, DatasetStore
from ml.models.registry import ModelRegistry
from ml.vocabulary import NONE_LABEL, Vocabulary

from ..core.config import REPO_ROOT, Settings
from ..core.errors import AppError, ConflictError, NotFoundError
from ..db.database import Database
from ..db.models import TrainingJob

if TYPE_CHECKING:
    from .image_datasets import ImageDatasetService

log = logging.getLogger("signova.training")


def readiness(stats: dict, vocabulary: Vocabulary, kind: str, min_per_class: int) -> dict:
    trainable, reasons = [], []
    for label, s in stats["labels"].items():
        n = s[kind]
        if n == 0:
            continue
        if not vocabulary.is_usable(label):
            reasons.append(f"{label}: not a validated vocabulary sign (excluded)")
            continue
        if n < min_per_class:
            reasons.append(f"{label}: {n}/{min_per_class} {kind} samples")
            continue
        trainable.append(label)
    real = [lab for lab in trainable if lab != NONE_LABEL]
    if len(real) < 2:
        reasons.insert(0, f"need >= 2 validated signs with >= {min_per_class} {kind} samples each "
                          f"(have {len(real)})")
    return {"ready": len(real) >= 2, "trainable_labels": sorted(trainable), "reasons": reasons}


class TrainingService:
    def __init__(self, db: Database, settings: Settings, datasets: DatasetStore, vocabulary: Vocabulary,
                 registry: ModelRegistry, image_datasets: "ImageDatasetService | None" = None):
        self.db = db
        self.settings = settings
        self.datasets = datasets
        self.vocabulary = vocabulary
        self.registry = registry
        self.image_datasets = image_datasets
        self._proc: subprocess.Popen | None = None
        self._job_id: str | None = None
        self._lock = threading.Lock()

    # ---- helpers ------------------------------------------------------------------------------
    def _run_dir(self, job_id: str) -> Path:
        return self.registry.run_dir(job_id)

    def _progress(self, job_id: str) -> dict:
        p = self._run_dir(job_id) / "progress.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {"phase": "queued", "epoch": 0, "epochs": 0, "message": "", "history": []}

    def _log_tail(self, job_id: str, n: int = 15) -> list[str]:
        p = self._run_dir(job_id) / "train.log"
        if not p.exists():
            return []
        return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]

    def _job_out(self, j: TrainingJob) -> dict:
        return {
            "id": j.id, "kind": j.kind, "dataset_version": j.dataset_version, "status": j.status,
            "params": j.params, "created_at": j.created_at.isoformat(),
            "finished_at": j.finished_at.isoformat() if j.finished_at else None,
            "model_id": j.model_id, "error": j.error, "progress": self._progress(j.id),
            "log_tail": self._log_tail(j.id),
        }

    # ---- lifecycle ------------------------------------------------------------------------------
    def active_image_dataset(self) -> str | None:
        """Image dataset used by the running job (so it cannot be deleted underneath it)."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            job_id = self._job_id
        with self.db.session() as s:
            j = s.get(TrainingJob, job_id)
            return (j.params or {}).get("image_dataset") if j else None

    def start(self, req: dict[str, Any]) -> dict:
        self.poll()
        if req.get("source") == "images":
            return self._start_images(req)
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise ConflictError("a training job is already running", code="TRAINING_IN_PROGRESS",
                                    details={"job_id": self._job_id})
            kind = req["kind"]
            stats = self.datasets.statistics()
            ready = readiness(stats, self.vocabulary, kind, req["min_samples_per_class"])
            if not ready["ready"]:
                raise AppError("dataset is not ready for training", code="DATASET_NOT_READY",
                               status_code=422, details=ready)
            dv = req["dataset_version"]
            try:
                if dv == "new":
                    labels = [lab for lab in stats["labels"] if self.vocabulary.is_usable(lab)]
                    dv = self.datasets.create_version(note=f"auto: {kind} training", labels=labels)["version"]
                else:
                    dv = self.datasets.load_version(dv)["version"]
            except DatasetError as exc:
                raise AppError(str(exc), code="DATASET_ERROR") from exc
            version = self.registry.next_version(kind)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            job_id = f"{kind}-v{version:03d}-{ts}"
            run = self._run_dir(job_id)
            run.mkdir(parents=True, exist_ok=True)
            python = self.settings.training_python or sys.executable
            cmd = [
                python, "-m", f"ml.training.train_{kind}",
                "--dataset-dir", str(self.datasets.root),
                "--models-dir", str(self.registry.models_dir),
                "--vocabulary", str(self.vocabulary.path),
                "--dataset-version", dv,
                "--model-id", job_id,
                "--epochs", str(req["epochs"]),
                "--seed", str(req["seed"]),
                "--lr", str(req["learning_rate"]),
                "--batch-size", str(req["batch_size"]),
                "--augment-copies", str(req["augment_copies"] if req["augment"] else 0),
                "--min-per-class", str(req["min_samples_per_class"]),
                "--patience", str(req.get("patience", 15)),
                "--device", req["device"],
            ]
            if not self.vocabulary.strict:
                cmd.append("--allow-unvalidated")
            return self._launch(job_id, kind, dv, cmd, req)

    def _start_images(self, req: dict[str, Any]) -> dict:
        """Static MLP on an imported image dataset (ml.training.train_isl_landmarks)."""
        if self.image_datasets is None:
            raise AppError("image datasets are not available", code="NOT_CONFIGURED")
        dataset_id = req["image_dataset"]
        if self.image_datasets.running_id() == dataset_id:
            raise ConflictError("this dataset is still being imported", code="IMPORT_IN_PROGRESS")
        ready = self.image_datasets.readiness(dataset_id, req["min_samples_per_class"])
        if not ready["ready"]:
            raise AppError("image dataset is not ready for training", code="DATASET_NOT_READY",
                           status_code=422, details=ready)
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise ConflictError("a training job is already running", code="TRAINING_IN_PROGRESS",
                                    details={"job_id": self._job_id})
            version = self.registry.next_version("static")
            ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            job_id = f"static-v{version:03d}-img-{ts}"
            run = self._run_dir(job_id)
            run.mkdir(parents=True, exist_ok=True)
            python = self.settings.training_python or sys.executable
            cmd = [
                python, "-m", "ml.training.train_isl_landmarks",
                "--work", str(self.image_datasets.work_dir(dataset_id)),
                "--dataset-id", dataset_id,
                "--models-dir", str(self.registry.models_dir),
                "--vocabulary", str(self.vocabulary.path),
                "--model-id", job_id,
                "--epochs", str(req["epochs"]),
                "--patience", str(req.get("patience", 15)),
                "--seed", str(req["seed"]),
                "--lr", str(req["learning_rate"]),
                "--batch-size", str(req["batch_size"]),
                "--aug-copies", str(req["augment_copies"] if req["augment"] else 0),
                "--min-per-class", str(req["min_samples_per_class"]),
                "--device", req["device"],
                # recorded studio samples of the same signs = a signer-independent test set
                "--samples-dir", str(self.settings.dataset_dir),
            ]
            if not self.vocabulary.strict:
                cmd.append("--allow-unvalidated")
            return self._launch(job_id, "static", f"images:{dataset_id}", cmd, req)

    def _launch(self, job_id: str, kind: str, dataset_version: str, cmd: list[str], req: dict[str, Any]) -> dict:
        """Start the training subprocess and record the job (caller holds self._lock)."""
        run = self._run_dir(job_id)
        log_fh = open(run / "train.log", "a", encoding="utf-8")
        try:
            self._proc = subprocess.Popen(
                cmd, cwd=str(REPO_ROOT), stdout=log_fh, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            log_fh.close()
        self._job_id = job_id
        with self.db.session() as s:
            job = TrainingJob(id=job_id, kind=kind, dataset_version=dataset_version, params=dict(req),
                              status="running")
            s.add(job)
            s.flush()
            return self._job_out(job)

    def poll(self) -> None:
        with self._lock:
            if self._proc is None or self._proc.poll() is None:
                return
            code = self._proc.returncode
            job_id = self._job_id
            self._proc, self._job_id = None, None
        with self.db.session() as s:
            job = s.get(TrainingJob, job_id)
            if job is None or job.status not in ("running", "queued"):
                return
            job.finished_at = datetime.now(timezone.utc)
            registered = any(m["id"] == job_id for m in self.registry.list())
            if code == 0 and registered:
                job.status, job.model_id = "succeeded", job_id
            else:
                job.status = "failed"
                prog = self._progress(job_id)
                tail = self._log_tail(job_id, 5)
                job.error = prog.get("message") or (tail[-1] if tail else f"exit code {code}")

    def cancel(self) -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                raise NotFoundError("no running training job")
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            job_id = self._job_id
            self._proc, self._job_id = None, None
        with self.db.session() as s:
            job = s.get(TrainingJob, job_id)
            job.status = "cancelled"
            job.finished_at = datetime.now(timezone.utc)
            return self._job_out(job)

    def status(self) -> dict:
        self.poll()
        with self.db.session() as s:
            jobs = list(s.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(10)))
            active = next((j for j in jobs if j.status in ("running", "queued")), None)
            return {"active": self._job_out(active) if active else None, "recent": [self._job_out(j) for j in jobs]}

    def get(self, job_id: str) -> dict:
        self.poll()
        with self.db.session() as s:
            j = s.get(TrainingJob, job_id)
            if j is None:
                raise NotFoundError(f"training job {job_id} not found")
            return self._job_out(j)

    def recover_stale(self) -> int:
        """Jobs left 'running' by a previous server process can never finish; mark them failed."""
        n = 0
        with self.db.session() as s:
            for j in s.scalars(select(TrainingJob).where(TrainingJob.status.in_(["running", "queued"]))):
                if j.id != self._job_id:
                    j.status, j.error = "failed", "server restarted while the job was running"
                    j.finished_at = datetime.now(timezone.utc)
                    n += 1
        return n

    def shutdown(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                log.warning("Stopping running training job %s on shutdown", self._job_id)
                self._proc.terminate()
