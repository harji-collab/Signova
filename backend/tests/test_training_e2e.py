"""End-to-end: record -> train (real subprocess) -> evaluate -> deploy -> live recognition -> rollback.

Uses synthetic geometric TEST FIXTURES (backend/tests/synth.py), not sign language data. The point
is to verify the pipeline mechanics, not to claim recognition accuracy.
"""
import json
import time

import numpy as np
import pytest

from ml.datasets.store import DatasetStore
from ml.models.registry import ModelRegistry
from ml.preprocessing.landmarks import LandmarkSequence
from ml.training.trainer import build_parser, run
from ml.vocabulary import Vocabulary

from .conftest import validate
from .synth import dynamic_frames, static_frames

pytestmark = pytest.mark.slow

SHAPE_FOR = {"HELLO": "A", "YES": "B", "NO": "D"}


def _record_static(client, n_per_class=12, signers=("s1", "s2", "s3", "s4")):
    for si, signer in enumerate(signers):
        rng = np.random.default_rng(100 + si)
        for gloss, shape in SHAPE_FOR.items():
            for k in range(n_per_class // len(signers) + 1):
                cx, cy = 0.35 + 0.05 * rng.random(), 0.35 + 0.05 * rng.random()
                r = client.post("/api/datasets/samples", json={
                    "label": gloss, "kind": "static", "signer_id": signer,
                    "frames": static_frames(shape, 12, rng=rng, cx=cx, cy=cy)})
                assert r.status_code == 201, r.text


def _wait_job(client, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get("/api/training/status").json()
        if st["active"] is None:
            return st["recent"][0]
        time.sleep(1.0)
    raise AssertionError("training did not finish in time")


def test_static_pipeline_via_api(client):
    validate(client, *SHAPE_FOR)
    _record_static(client)
    stats = client.get("/api/datasets/statistics").json()
    assert stats["readiness"]["static"]["ready"], stats["readiness"]
    r = client.post("/api/training/start", json={"kind": "static", "epochs": 25, "augment_copies": 2})
    assert r.status_code == 202, r.text
    assert client.post("/api/training/start", json={"kind": "static"}).status_code == 409  # one job at a time
    job = _wait_job(client)
    assert job["status"] == "succeeded", (job["error"], job["log_tail"])
    model_id = job["model_id"]
    assert job["progress"]["history"], "per-epoch history must be reported"

    models = client.get("/api/models").json()
    assert models["static"]["state"] == "untrained"  # NOT deployed automatically
    cand = next(m for m in models["versions"] if m["id"] == model_id)
    assert cand["status"] == "candidate" and cand["metrics"]["signer_independent"] is True

    ev = client.get(f"/api/evaluation/metrics?model_id={model_id}").json()
    assert set(ev["confusion_matrix"]["labels"]) == set(SHAPE_FOR)
    assert ev["latency_ms"]["provider"] == "CPUExecutionProvider" and ev["model_size_bytes"] > 0
    assert ev["metrics"]["accuracy"] is not None and 0.0 <= ev["metrics"]["accuracy"] <= 1.0

    assert client.post(f"/api/models/{model_id}/deploy", json={"confirm": False}).status_code == 400
    dep = client.post(f"/api/models/{model_id}/deploy", json={"confirm": True}).json()
    assert dep["status"] == "deployed"

    # stateless prediction with the deployed ONNX model
    pr = client.post("/api/recognition/predict", json={"frames": static_frames("A", 12), "kind": "static"}).json()
    assert pr["status"] in ("accepted", "uncertain", "unknown") and pr["model_id"] == model_id

    # live websocket recognition with the deployed model
    with client.websocket_connect("/ws/recognition") as ws:
        sess = ws.receive_json()
        assert sess["models"]["static"]["state"] == "deployed"
        for f in static_frames("B", 30, rng=np.random.default_rng(7)):
            ws.send_text(json.dumps({"type": "frame", "frame": f}))
        preds = []
        for _ in range(60):
            m = ws.receive_json()
            if m["type"] == "prediction":
                preds.append(m["prediction"])
                break
        assert preds and preds[0]["model_kind"] == "static"

    # retrain -> second candidate is compared against the deployed model; rollback works
    r = client.post("/api/training/start", json={"kind": "static", "epochs": 10, "augment_copies": 0,
                                                 "dataset_version": "latest"})
    job2 = _wait_job(client)
    assert job2["status"] == "succeeded", job2["error"]
    ev2 = client.get(f"/api/evaluation/metrics?model_id={job2['model_id']}").json()
    assert ev2["comparison"]["deployed_model_id"] == model_id
    client.post(f"/api/models/{job2['model_id']}/deploy", json={"confirm": True})
    rb = client.post("/api/models/rollback/static").json()
    assert rb["id"] == model_id and rb["status"] == "deployed"

    # a deploy done out-of-process (the evaluate CLI) is picked up by the running server
    ModelRegistry(client.app.state.services.settings.models_dir).deploy(job2["model_id"])
    deadline = time.time() + 5
    while time.time() < deadline:
        clf = client.app.state.services.models.get("static")
        if clf is not None and clf.model_id == job2["model_id"]:
            break
        time.sleep(0.3)
    else:
        pytest.fail("server did not pick up the out-of-process deploy")


def test_dynamic_training_in_process(settings, tmp_path):
    vocab = Vocabulary(settings.vocabulary_path)
    for g in ("THANK_YOU", "HELP", "WAIT"):
        vocab.set_validation(g, "validated", "test-suite", "fixture")
    store = DatasetStore(settings.dataset_dir)
    patterns = {"THANK_YOU": "wave", "HELP": "circle", "WAIT": "down"}
    for si, signer in enumerate(("a", "b", "c", "d")):
        rng = np.random.default_rng(si)
        for gloss, pat in patterns.items():
            for _ in range(4):
                seq = LandmarkSequence.from_dicts(dynamic_frames(pat, int(rng.integers(24, 36)), rng=rng))
                store.add_sample(seq, gloss, "dynamic", signer)
    args = build_parser("dynamic").parse_args([
        "--dataset-dir", str(settings.dataset_dir), "--models-dir", str(settings.models_dir),
        "--vocabulary", str(settings.vocabulary_path), "--epochs", "8", "--augment-copies", "1",
        "--min-per-class", "10", "--model-id", "dyn-test"])
    assert run(args, "dynamic") == 0
    reg = ModelRegistry(settings.models_dir)
    entry = reg.get("dyn-test")
    assert entry["kind"] == "dynamic" and entry["status"] == "candidate"
    ev = reg.evaluation("dyn-test")
    assert len(ev["per_class"]) == 3 and ev["split"]["signer_independent"]


def test_insufficient_data_exits_2_without_registering(settings):
    vocab = Vocabulary(settings.vocabulary_path)
    vocab.set_validation("HELLO", "validated", "t", "fixture")
    store = DatasetStore(settings.dataset_dir)
    for _ in range(3):
        store.add_sample(LandmarkSequence.from_dicts(static_frames("A", 10)), "HELLO", "static", "s1")
    args = build_parser("static").parse_args([
        "--dataset-dir", str(settings.dataset_dir), "--models-dir", str(settings.models_dir),
        "--vocabulary", str(settings.vocabulary_path), "--model-id", "nope"])
    assert run(args, "static") == 2
    assert ModelRegistry(settings.models_dir).list() == []
    prog = json.loads((settings.models_dir / "runs" / "nope" / "progress.json").read_text())
    assert prog["phase"] == "failed" and "at least 2" in prog["message"]
