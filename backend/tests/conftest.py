from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import REPO_ROOT, Settings
from backend.app.main import create_app
from ml.preprocessing.features import FeatureConfig


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    # Tests model a fresh install: copy the candidate vocabulary but reset every
    # validation, so results do not depend on which signs the owner has validated.
    vocab = tmp_path / "vocabulary.json"
    data = json.loads((REPO_ROOT / "ml" / "datasets" / "vocabulary.json").read_text(encoding="utf-8"))
    for entry in data["entries"]:
        entry["validation"] = {"status": "unvalidated", "validated_by": None, "reference": None,
                               "validated_at": None, "notes": None}
    vocab.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (tmp_path / "assets").mkdir()
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        dataset_dir=tmp_path / "dataset",
        vocabulary_path=vocab,
        models_dir=tmp_path / "models",
        assets_dir=tmp_path / "assets",
        ollama_url="http://127.0.0.1:9",  # closed port: Ollama deliberately unavailable
        ollama_timeout_s=2.0,
        log_level="WARNING",
    )


@pytest.fixture()
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def validate(client, *glosses: str, motion: str | None = None) -> None:
    for g in glosses:
        r = client.post(f"/api/vocabulary/{g}/validation", json={
            "status": "validated", "validated_by": "test-suite", "reference": "unit-test fixture", "motion": motion})
        assert r.status_code == 200, r.text


class FakeClassifier:
    """Deterministic stand-in implementing the GestureClassifier protocol."""

    def __init__(self, kind: str, labels: list[str], probs: list[float] | None = None, fn=None):
        self.model_id = f"fake-{kind}"
        self.kind = kind
        self.labels = labels
        self.feature_config = FeatureConfig()
        self._probs = np.asarray(probs, np.float32) if probs is not None else None
        self._fn = fn
        self.calls = 0

    def predict_proba(self, x):
        self.calls += 1
        if self._fn is not None:
            return np.asarray(self._fn(x), np.float32)
        return self._probs


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")
