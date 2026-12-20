"""Add the dataset's 35 alphabet/number classes to SIGNOVA's validation-gated vocabulary.

The validation record states its provenance honestly: the labels come from the dataset's folder
names supplied by the project owner; they have NOT been verified by a qualified ISL signer. Re-run
`dataset_cli validate/reject` with a signer's review to replace this record.

    .venv\\Scripts\\python -m ml.datasets.isl_images.register_vocabulary --dataset-name "Indian (42,745 images)"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.vocabulary import Vocabulary, VocabularyEntry, char_of

from .labels import WORK_DIR

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocabulary", default=str(ROOT / "ml" / "datasets" / "vocabulary.json"))
    ap.add_argument("--work", default=str(WORK_DIR))
    ap.add_argument("--dataset-name", default="user-supplied ISL alphabet/number image dataset")
    a = ap.parse_args()
    vocab = Vocabulary(Path(a.vocabulary))
    analysis = json.loads((Path(a.work) / "analysis.json").read_text(encoding="utf-8"))
    hands = {}
    runs = sorted((ROOT / "ml" / "models" / "runs").glob("static-*isl-alnum-mlp*/metadata.json"))
    if runs:
        hands = json.loads(runs[-1].read_text(encoding="utf-8"))["dataset"]["hand_profile"]
    added, updated = [], []
    for gloss in analysis["class_counts"]:
        ch = char_of(gloss)
        if ch is None:
            continue
        is_digit = ch.isdigit()
        if vocab.get(gloss) is None:
            vocab.add_entry(VocabularyEntry(
                gloss=gloss, english=ch, tamil=ch, category="number" if is_digit else "fingerspelling",
                english_synonyms=[f"number {ch}"] if is_digit else [f"letter {ch}"]))
            added.append(gloss)
        vocab.set_validation(
            gloss, "validated",
            validated_by="dataset folder labels supplied by the project owner (not reviewed by an ISL signer)",
            reference=f"{a.dataset_name}; class folder '{ch}' ({analysis['class_counts'][gloss]} images)",
            notes="Static handshape as performed by the dataset's main signer. Regional ISL variants exist; "
                  "have a qualified ISL signer confirm before relying on it.",
            motion="static", hands=(hands.get(gloss) or {}).get("hands"))
        updated.append(gloss)
    print(f"added {len(added)} entries, recorded validation for {len(updated)}: {', '.join(updated)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
