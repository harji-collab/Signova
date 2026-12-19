"""Corrections, the human review queue, and the curated language-example pool.

Nothing here trains or deploys a model. Approved gesture corrections become dataset samples
(source="correction") that are only used when a user explicitly starts a new training run.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from ml.datasets.store import DatasetError, DatasetStore
from ml.preprocessing.landmarks import LandmarkSequence
from ml.vocabulary import Vocabulary

from ..core.errors import AppError, ConflictError, NotFoundError
from ..db.database import Database
from ..db.models import FeedbackItem, LanguageExample

HELDOUT_FRACTION = 0.2


def _iso(dt):
    return dt.isoformat() if dt else None


def feedback_out(f: FeedbackItem) -> dict:
    return {
        "id": f.id, "user_id": f.user_id, "kind": f.kind, "predicted": f.predicted, "corrected": f.corrected,
        "context": f.context, "sample_kind": f.sample_kind, "has_landmarks": bool(f.landmarks_path),
        "consent_training": f.consent_training, "consent_adaptation": f.consent_adaptation, "status": f.status,
        "review_note": f.review_note, "resulting_sample_id": f.resulting_sample_id,
        "created_at": _iso(f.created_at), "reviewed_at": _iso(f.reviewed_at),
    }


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def example_hash(glosses: list[str], lang: str, text: str) -> str:
    key = json.dumps([glosses, lang, normalize_text(text)], ensure_ascii=False)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def heldout_by_hash(h: str) -> bool:
    """Deterministic assignment: the same example always lands in the same split."""
    return int(h[:8], 16) / 0xFFFFFFFF < HELDOUT_FRACTION


class FeedbackService:
    def __init__(self, db: Database, datasets: DatasetStore, vocabulary: Vocabulary, feedback_dir: Path):
        self.db = db
        self.datasets = datasets
        self.vocabulary = vocabulary
        self.feedback_dir = Path(feedback_dir)

    # ---- feedback -------------------------------------------------------------------------------
    def create(self, req: dict[str, Any]) -> dict:
        kind = req["kind"]
        warnings: list[str] = []
        if kind == "gesture_label":
            if not self.vocabulary.is_usable(req["corrected"]):
                raise AppError(f"{req['corrected']} is not a validated vocabulary sign", code="UNKNOWN_GLOSS")
        frames = req.get("frames")
        if frames and kind == "gesture_label" and not req.get("consent_training"):
            frames = None
            warnings.append("landmarks discarded: consent_training is false")
        if frames and kind == "gesture_label" and not req.get("sample_kind"):
            raise AppError("sample_kind is required when landmarks are attached", code="VALIDATION_ERROR")
        if frames and kind == "language":
            frames = None
            warnings.append("landmarks are not stored for language feedback")
        with self.db.session() as s:
            item = FeedbackItem(
                user_id=req.get("user_id") or "local", kind=kind, predicted=req.get("predicted"),
                corrected=req["corrected"], context=req.get("context"), sample_kind=req.get("sample_kind"),
                consent_training=bool(req.get("consent_training")),
                consent_adaptation=bool(req.get("consent_adaptation")),
            )
            s.add(item)
            s.flush()
            if frames:
                seq = LandmarkSequence.from_dicts(frames)
                if seq.hand_frame_count() == 0:
                    raise AppError("attached landmarks contain no hands", code="INVALID_LANDMARKS")
                self.feedback_dir.mkdir(parents=True, exist_ok=True)
                p = self.feedback_dir / f"{item.id}.npz"
                p.write_bytes(seq.to_npz_bytes())
                item.landmarks_path = str(p)
            out = feedback_out(item)
        out["warnings"] = warnings
        return out

    def list(self, status: str | None = None, kind: str | None = None, limit: int = 100) -> tuple[list[dict], int]:
        with self.db.session() as s:
            q = select(FeedbackItem)
            cq = select(func.count()).select_from(FeedbackItem)
            if status:
                q, cq = q.where(FeedbackItem.status == status), cq.where(FeedbackItem.status == status)
            if kind:
                q, cq = q.where(FeedbackItem.kind == kind), cq.where(FeedbackItem.kind == kind)
            items = [feedback_out(f) for f in s.scalars(q.order_by(FeedbackItem.created_at.desc()).limit(limit))]
            return items, int(s.scalar(cq) or 0)

    def review(self, item_id: str, decision: dict) -> dict:
        with self.db.session() as s:
            f = s.get(FeedbackItem, item_id)
            if f is None:
                raise NotFoundError(f"feedback {item_id} not found")
            if f.status != "pending":
                raise ConflictError(f"feedback already {f.status}")
            f.review_note = decision.get("note", "")
            f.reviewed_at = datetime.now(timezone.utc)
            if decision["decision"] == "reject":
                f.status = "rejected"
                self._drop_landmarks(f)
                return feedback_out(f)
            # approve
            if f.kind == "gesture_label" and f.landmarks_path:
                label = decision.get("label_override") or f.corrected
                if not self.vocabulary.is_usable(label):
                    raise AppError(f"{label} is not a validated vocabulary sign", code="UNKNOWN_GLOSS")
                seq = LandmarkSequence.from_npz_bytes(Path(f.landmarks_path).read_bytes())
                try:
                    meta = self.datasets.add_sample(
                        seq, label=label, kind=f.sample_kind or "static",
                        signer_id=decision.get("signer_id") or f.user_id, source="correction",
                        notes=f"approved correction {f.id} (predicted {f.predicted})",
                    )
                except DatasetError as exc:
                    raise AppError(f"cannot add sample: {exc}", code="DATASET_ERROR") from exc
                f.resulting_sample_id = meta.id
                self._drop_landmarks(f)
            elif f.kind == "language" and f.consent_adaptation:
                ctx = f.context or {}
                glosses = ctx.get("glosses")
                lang = ctx.get("target_language", "en")
                if isinstance(glosses, list) and glosses:
                    ex = self.add_example(glosses, lang, f.corrected, origin="correction", user_id=f.user_id,
                                          consent=True, split=None, session=s)
                    f.resulting_sample_id = ex["id"] if ex else None
            f.status = "approved"
            return feedback_out(f)

    @staticmethod
    def _drop_landmarks(f: FeedbackItem) -> None:
        if f.landmarks_path:
            p = Path(f.landmarks_path)
            if p.exists():
                p.unlink()
            f.landmarks_path = None

    # ---- language examples (adaptation pool) ------------------------------------------------
    def add_example(self, glosses: list[str], lang: str, text: str, origin: str, user_id: str | None,
                    consent: bool, split: str | None, session=None) -> dict | None:
        unknown = [g for g in glosses if self.vocabulary.get(g) is None]
        if unknown:
            raise AppError(f"unknown glosses: {unknown}", code="UNKNOWN_GLOSS")
        text = text.strip()
        if not text:
            raise AppError("text is empty", code="VALIDATION_ERROR")
        h = example_hash(glosses, lang, text)

        def _do(s):
            if s.scalar(select(LanguageExample).where(LanguageExample.content_hash == h)):
                return None  # deduplicated
            ex = LanguageExample(gloss_sequence=glosses, target_language=lang, text=text, origin=origin,
                                 split=split or ("heldout" if heldout_by_hash(h) else "train"),
                                 user_id=user_id, consent=consent, content_hash=h)
            s.add(ex)
            s.flush()
            return {"id": ex.id, "split": ex.split, "content_hash": h}

        if session is not None:
            return _do(session)
        with self.db.session() as s:
            return _do(s)

    def list_examples(self, split: str | None = None) -> list[LanguageExample]:
        with self.db.session() as s:
            q = select(LanguageExample)
            if split:
                q = q.where(LanguageExample.split == split)
            return list(s.scalars(q.order_by(LanguageExample.created_at)))

    def example_counts(self) -> dict[str, int]:
        exs = self.list_examples()
        return {
            "total": len(exs),
            "train": sum(e.split == "train" for e in exs),
            "heldout": sum(e.split == "heldout" for e in exs),
            "consented_corrections": sum(e.origin == "correction" and e.consent for e in exs),
            "curated": sum(e.origin == "curated" for e in exs),
        }
