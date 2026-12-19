"""Loads deployed classifiers from the model registry and reports honest model state."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

from ml.models.classifier import OnnxGestureClassifier
from ml.models.registry import ModelRegistry, RegistryError

log = logging.getLogger("signova.models")

UNTRAINED_STEPS = {
    "static": [
        "Validate the signs you will use: POST /api/vocabulary/{gloss}/validation (needs validated_by + reference).",
        "Record >= 10 static samples per sign (>= 2 signs) in the Training Studio, or run: "
        "python -m ml.collection.collect --label HELLO --kind static --signer s01",
        "Optionally record the reserved _NONE class (resting / non-sign hands) to improve unknown-gesture rejection.",
        "Train: POST /api/training/start {\"kind\": \"static\"}  or  python -m ml.training.train_static",
        "Review metrics: GET /api/evaluation/metrics?model_id=<id>",
        "Deploy explicitly: POST /api/models/<id>/deploy {\"confirm\": true}",
    ],
    "dynamic": [
        "Validate the signs you will use: POST /api/vocabulary/{gloss}/validation.",
        "Record >= 10 dynamic samples per sign (>= 2 signs) in the Training Studio, or run: "
        "python -m ml.collection.collect --label THANK_YOU --kind dynamic --signer s01",
        "Train: POST /api/training/start {\"kind\": \"dynamic\"}  or  python -m ml.training.train_dynamic",
        "Review metrics, then deploy explicitly: POST /api/models/<id>/deploy {\"confirm\": true}",
    ],
}


class ModelService:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self._lock = threading.Lock()
        self._loaded: dict[str, OnnxGestureClassifier | None] = {"static": None, "dynamic": None}
        self._errors: dict[str, str] = {}
        self._registry_mtime: float | None = None
        self._last_check = 0.0

    def _registry_stamp(self) -> float | None:
        try:
            return self.registry.path.stat().st_mtime
        except OSError:
            return None

    def _maybe_reload(self) -> None:
        """Pick up deploy/rollback done outside this process (e.g. the evaluate CLI). Throttled stat()."""
        now = time.monotonic()
        if now - self._last_check < 1.0:
            return
        self._last_check = now
        if self._registry_stamp() != self._registry_mtime:
            self.reload()

    def reload(self) -> None:
        with self._lock:
            self._registry_mtime = self._registry_stamp()
            for kind in ("static", "dynamic"):
                self._errors.pop(kind, None)
                entry = self.registry.deployed(kind)  # type: ignore[arg-type]
                if entry is None:
                    self._loaded[kind] = None
                    continue
                current = self._loaded.get(kind)
                if current is not None and current.model_id == entry["id"]:
                    continue
                try:
                    self._loaded[kind] = OnnxGestureClassifier(self.registry.run_dir(entry["id"]))
                    log.info("Loaded %s model %s", kind, entry["id"])
                except Exception as exc:  # corrupted/missing weights must not crash the API
                    log.error("Failed to load %s model %s: %s", kind, entry["id"], exc)
                    self._loaded[kind] = None
                    self._errors[kind] = f"{type(exc).__name__}: {exc}"

    def get(self, kind: str) -> OnnxGestureClassifier | None:
        self._maybe_reload()
        return self._loaded.get(kind)

    def info(self) -> dict[str, Any]:
        self._maybe_reload()
        out = {}
        for kind in ("static", "dynamic"):
            clf = self._loaded.get(kind)
            out[kind] = (
                {"state": "deployed", "model_id": clf.model_id, "labels": clf.labels}
                if clf
                else {"state": "load_error" if kind in self._errors else "untrained",
                      "detail": self._errors.get(kind, "")}
            )
        return out

    def kind_state(self, kind: str) -> dict[str, Any]:
        self._maybe_reload()
        entry = self.registry.deployed(kind)  # type: ignore[arg-type]
        if kind in self._errors:
            return {"kind": kind, "state": "load_error", "deployed": entry, "detail": self._errors[kind],
                    "setup_steps": ["Re-deploy a working model or roll back: POST /api/models/rollback/" + kind]}
        if entry is None:
            return {
                "kind": kind,
                "state": "untrained",
                "deployed": None,
                "detail": f"No {kind} gesture model is deployed. Recognition of {kind} signs is unavailable "
                          "until you collect data, train and deploy a model.",
                "setup_steps": UNTRAINED_STEPS[kind],
            }
        return {"kind": kind, "state": "deployed", "deployed": entry, "detail": "", "setup_steps": []}

    def deploy(self, model_id: str, notes: str = "") -> dict:
        entry = self.registry.deploy(model_id, notes)
        self.reload()
        if entry["kind"] in self._errors:
            raise RegistryError(f"model deployed but failed to load: {self._errors[entry['kind']]}")
        return entry

    def rollback(self, kind: str) -> dict:
        entry = self.registry.rollback(kind)  # type: ignore[arg-type]
        self.reload()
        return entry
