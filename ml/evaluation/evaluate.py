"""Re-evaluate registered models on a dataset version, benchmark latency, and compare models.

    python -m ml.evaluation.evaluate --model-id static-v001-...                     # stored report
    python -m ml.evaluation.evaluate --model-id static-v001-... --dataset-version v0003   # fresh eval on ALL samples of v0003
    python -m ml.evaluation.evaluate --compare static-v001-... static-v002-... --dataset-version v0003
    python -m ml.evaluation.evaluate --list
    python -m ml.evaluation.evaluate --deploy static-v002-...   |   --rollback static

Note: evaluating a model on samples it was trained on inflates scores. Fresh evaluation reports
how many of the evaluated samples were part of the model's training run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.datasets.store import DatasetError, DatasetStore  # noqa: E402
from ml.evaluation.metrics import classification_report  # noqa: E402
from ml.models.classifier import OnnxGestureClassifier  # noqa: E402
from ml.models.registry import ModelRegistry, RegistryError  # noqa: E402
from ml.preprocessing.preprocess import featurize  # noqa: E402


def evaluate_on_version(registry: ModelRegistry, store: DatasetStore, model_id: str, version: str) -> dict:
    clf = OnnxGestureClassifier(registry.run_dir(model_id))
    manifest = store.load_version(version)
    trained_on = set(clf.metadata.get("sample_ids", []))
    xs, ys, seen = [], [], 0
    for s in manifest["samples"]:
        if s["kind"] != clf.kind or s["label"] not in clf.labels:
            continue
        try:
            seq = store.load_sequence(s["id"], verify_hash=s["sha256"])
            xs.append(featurize(seq, clf.kind, clf.feature_config, s.get("dominant_hand", "right")))
        except (KeyError, ValueError, DatasetError):
            continue
        ys.append(clf.labels.index(s["label"]))
        seen += s["id"] in trained_on
    if not xs:
        raise DatasetError("no evaluable samples for this model in the dataset version")
    X, y = np.stack(xs), np.asarray(ys)
    probs = clf.predict_proba(X).reshape(len(y), -1)
    rep = classification_report(y, probs.argmax(1), clf.labels)
    rep["samples_seen_in_training"] = int(seen)
    rep["dataset_version"] = manifest["version"]
    rep["model_id"] = model_id
    rep["latency_ms"] = clf.benchmark(200)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--dataset-dir", default=str(ROOT / "ml" / "datasets" / "local"))
    ap.add_argument("--model-id")
    ap.add_argument("--dataset-version")
    ap.add_argument("--compare", nargs=2, metavar=("MODEL_A", "MODEL_B"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--deploy", metavar="MODEL_ID")
    ap.add_argument("--rollback", choices=["static", "dynamic"])
    a = ap.parse_args()
    reg = ModelRegistry(Path(a.models_dir))
    store = DatasetStore(Path(a.dataset_dir))
    try:
        if a.list:
            for m in reg.list():
                mt = m.get("metrics", {})
                print(f"{m['id']:<34} {m['status']:<10} acc={mt.get('accuracy')} f1={mt.get('macro_f1')} "
                      f"signer_indep={mt.get('signer_independent')} data={m['dataset_version']}")
            return 0
        if a.deploy:
            print(json.dumps(reg.deploy(a.deploy, notes="deployed via CLI"), indent=1))
            print("Restart the backend (or deploy through the API) so it loads the new model.")
            return 0
        if a.rollback:
            print(json.dumps(reg.rollback(a.rollback), indent=1))
            return 0
        if a.compare:
            if not a.dataset_version:
                ap.error("--compare needs --dataset-version")
            out = {mid: evaluate_on_version(reg, store, mid, a.dataset_version) for mid in a.compare}
            for mid, rep in out.items():
                print(f"{mid}: accuracy={rep['metrics']['accuracy']} macro_f1={rep['metrics']['macro_f1']} "
                      f"n={rep['metrics']['test_samples']} seen_in_training={rep['samples_seen_in_training']} "
                      f"latency_mean={rep['latency_ms']['mean']}ms")
            return 0
        if a.model_id and a.dataset_version:
            print(json.dumps(evaluate_on_version(reg, store, a.model_id, a.dataset_version), indent=1))
            return 0
        if a.model_id:
            ev = reg.evaluation(a.model_id)
            if ev is None:
                print("no evaluation report")
                return 2
            ev.pop("training_history", None)
            print(json.dumps(ev, indent=1))
            return 0
        ap.print_help()
        return 0
    except (RegistryError, DatasetError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
