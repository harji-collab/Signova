"""Model registry: versioned gesture classifiers with evaluation metadata and deployment state.

Each trained model lives in ml/models/runs/<model_id>/ with:
    model.onnx        exported classifier (logits output)
    metadata.json     labels, feature config, temperature, dataset version, metrics, split info
    evaluation.json   full evaluation report (confusion matrix, per-class metrics, latency)
    train.log         training log

registry.json indexes them. Status lifecycle:
    candidate --deploy--> deployed --(another deploy)--> archived
    rollback = re-deploy the most recent previously-deployed model of the same kind.
Only one model per kind ("static" / "dynamic") is deployed at a time. Kind "image" holds
image classifiers trained for COMPARISON only (e.g. a CNN baseline): SIGNOVA streams landmarks,
never camera images, so image models are registered with their evaluation but cannot be deployed. Registration of a
model only happens after a real training run produced weights and an evaluation report;
nothing in this module creates models.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ml.fsutil import replace_with_retry
Kind = Literal["static", "dynamic", "image"]
DEPLOYABLE_KINDS = ("static", "dynamic")
_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RegistryError(ValueError):
    pass


class ModelRegistry:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.runs_dir = self.models_dir / "runs"
        self.path = self.models_dir / "registry.json"

    # ---- persistence ---------------------------------------------------------------------
    def _read(self) -> dict:
        if not self.path.exists():
            return {"models": [], "deploy_history": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.models_dir), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
        replace_with_retry(tmp, self.path)

    # ---- queries -------------------------------------------------------------------------
    def list(self, kind: Kind | None = None) -> list[dict]:
        with _LOCK:
            models = self._read()["models"]
        if kind:
            models = [m for m in models if m["kind"] == kind]
        return sorted(models, key=lambda m: (m["kind"], m["version"]))

    def get(self, model_id: str) -> dict:
        for m in self.list():
            if m["id"] == model_id:
                return m
        raise RegistryError(f"model {model_id} not found")

    def deployed(self, kind: Kind) -> dict | None:
        for m in self.list(kind):
            if m["status"] == "deployed":
                return m
        return None

    def run_dir(self, model_id: str) -> Path:
        return self.runs_dir / model_id

    def evaluation(self, model_id: str) -> dict | None:
        p = self.run_dir(model_id) / "evaluation.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def metadata(self, model_id: str) -> dict:
        p = self.run_dir(model_id) / "metadata.json"
        if not p.exists():
            raise RegistryError(f"metadata missing for {model_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    def next_version(self, kind: Kind) -> int:
        vs = [m["version"] for m in self.list(kind)]
        return (max(vs) + 1) if vs else 1

    # ---- mutations -----------------------------------------------------------------------
    def register(self, model_id: str, kind: Kind, version: int, summary: dict[str, Any]) -> dict:
        run = self.run_dir(model_id)
        for required in ("model.onnx", "metadata.json", "evaluation.json"):
            if not (run / required).exists():
                raise RegistryError(f"cannot register {model_id}: {required} missing (training incomplete)")
        entry = {
            "id": model_id,
            "kind": kind,
            "version": version,
            "status": "candidate",
            "created_at": _now(),
            "deployed_at": None,
            "notes": "",
            "deployable": kind in DEPLOYABLE_KINDS,
            **summary,
        }
        with _LOCK:
            data = self._read()
            if any(m["id"] == model_id for m in data["models"]):
                raise RegistryError(f"model {model_id} already registered")
            data["models"].append(entry)
            self._write(data)
        return entry

    def deploy(self, model_id: str, notes: str = "") -> dict:
        with _LOCK:
            data = self._read()
            target = next((m for m in data["models"] if m["id"] == model_id), None)
            if target is None:
                raise RegistryError(f"model {model_id} not found")
            if target["status"] == "failed":
                raise RegistryError("cannot deploy a failed model")
            if target["kind"] not in DEPLOYABLE_KINDS:
                raise RegistryError(f"{model_id} is a comparison-only {target['kind']} model: SIGNOVA's live pipeline "
                                    "streams landmarks, not camera images, so it cannot be deployed")
            if not (self.run_dir(model_id) / "model.onnx").exists():
                raise RegistryError("model weights missing on disk")
            for m in data["models"]:
                if m["kind"] == target["kind"] and m["status"] == "deployed" and m["id"] != model_id:
                    m["status"] = "archived"
            target["status"] = "deployed"
            target["deployed_at"] = _now()
            if notes:
                target["notes"] = notes
            data["deploy_history"].append({"kind": target["kind"], "model_id": model_id, "at": target["deployed_at"]})
            self._write(data)
            return target

    def rollback(self, kind: Kind) -> dict:
        """Re-deploy the previously deployed model of this kind."""
        with _LOCK:
            data = self._read()
            history = [h for h in data["deploy_history"] if h["kind"] == kind]
            current = next((m for m in data["models"] if m["kind"] == kind and m["status"] == "deployed"), None)
            current_id = current["id"] if current else None
            for h in reversed(history):
                if h["model_id"] == current_id:
                    continue
                cand = next((m for m in data["models"] if m["id"] == h["model_id"]), None)
                if cand and cand["status"] != "failed" and (self.run_dir(cand["id"]) / "model.onnx").exists():
                    break
            else:
                raise RegistryError(f"no previous {kind} deployment to roll back to")
        return self.deploy(cand["id"], notes=f"rollback from {current_id}")

    def undeploy(self, kind: Kind) -> None:
        with _LOCK:
            data = self._read()
            for m in data["models"]:
                if m["kind"] == kind and m["status"] == "deployed":
                    m["status"] = "archived"
            self._write(data)
