"""Dataset & vocabulary management from the command line.

    python -m ml.datasets.dataset_cli stats
    python -m ml.datasets.dataset_cli list --label HELLO
    python -m ml.datasets.dataset_cli delete <sample_id>
    python -m ml.datasets.dataset_cli version --note "after session 2"
    python -m ml.datasets.dataset_cli versions
    python -m ml.datasets.dataset_cli validate HELLO --by "A. Signer (ISL teacher)" --reference "ISLRTC dictionary: HELLO" --motion dynamic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.datasets.store import DatasetError, DatasetStore  # noqa: E402
from ml.vocabulary import Vocabulary  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(ROOT / "ml" / "datasets" / "local"))
    ap.add_argument("--vocabulary", default=str(ROOT / "ml" / "datasets" / "vocabulary.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    p = sub.add_parser("list")
    p.add_argument("--label")
    p.add_argument("--kind", choices=["static", "dynamic"])
    p.add_argument("--signer")
    p = sub.add_parser("delete")
    p.add_argument("sample_id")
    p = sub.add_parser("version")
    p.add_argument("--note", default="")
    sub.add_parser("versions")
    p = sub.add_parser("validate")
    p.add_argument("gloss")
    p.add_argument("--by", required=True, help="who verified the sign (qualified ISL signer / reviewer)")
    p.add_argument("--reference", required=True, help="dictionary entry, video id, or other source used")
    p.add_argument("--motion", choices=["static", "dynamic"])
    p.add_argument("--hands", choices=["one", "two"])
    p.add_argument("--notes")
    p = sub.add_parser("reject")
    p.add_argument("gloss")
    p.add_argument("--by", required=True)
    p.add_argument("--notes")
    a = ap.parse_args()

    store = DatasetStore(Path(a.dataset_dir))
    vocab = Vocabulary(Path(a.vocabulary))
    try:
        if a.cmd == "stats":
            print(json.dumps(store.statistics(), indent=1))
            print(json.dumps(vocab.summary(), indent=1))
        elif a.cmd == "list":
            for m in store.list_samples(a.label, a.kind, a.signer):
                print(f"{m.id}  {m.label:<12} {m.kind:<8} {m.signer_id:<8} {m.n_frames:>4}f  {m.source:<10} {m.created_at}")
        elif a.cmd == "delete":
            print("deleted" if store.delete_sample(a.sample_id) else "not found")
        elif a.cmd == "version":
            m = store.create_version(a.note)
            print(f"created {m['version']} with {m['n_samples']} samples: {m['label_counts']}")
        elif a.cmd == "versions":
            for v in store.list_versions():
                print(f"{v['version']}  {v['created_at']}  n={v['n_samples']}  {v['note']}")
        elif a.cmd == "validate":
            e = vocab.set_validation(a.gloss, "validated", a.by, a.reference, a.notes, a.motion, a.hands)
            print(f"{e.gloss} validated by {e.validation.validated_by} ({e.validation.reference})")
        elif a.cmd == "reject":
            e = vocab.set_validation(a.gloss, "rejected", a.by, None, a.notes)
            print(f"{e.gloss} marked rejected")
    except (DatasetError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
