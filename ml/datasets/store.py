"""File-based landmark dataset store with immutable versions.

Layout (root defaults to ml/datasets/local, git-ignored because it is biometric data):

    <root>/samples/<sample_id>.npz    landmark arrays (see LandmarkSequence) - no images
    <root>/samples/<sample_id>.json   metadata (label, kind, signer, source, ...)
    <root>/versions/vNNNN.json        frozen manifest: sample ids + content hashes + counts

A dataset *version* is an immutable snapshot used for training, so a trained model can always
be traced back to the exact samples it saw. Deleting a sample never mutates past versions;
training on a version whose samples were deleted fails loudly instead of silently changing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal, Optional

from ml.preprocessing.landmarks import LandmarkSequence
from ml.fsutil import replace_with_retry

SampleKind = Literal["static", "dynamic"]
SAMPLE_ID_RE = re.compile(r"^[a-f0-9]{32}$")
VERSION_RE = re.compile(r"^v\d{4}$")
SIGNER_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

MIN_FRAMES = {"static": 3, "dynamic": 8}
MAX_FRAMES = 300


class DatasetError(ValueError):
    pass


@dataclass
class SampleMeta:
    id: str
    label: str
    kind: SampleKind
    signer_id: str
    created_at: str
    n_frames: int
    hand_frames: int
    duration_ms: float
    source: str = "studio"            # studio | cli | correction
    dominant_hand: str = "right"
    session_id: Optional[str] = None
    notes: Optional[str] = None
    sha256: str = ""
    extra: dict = field(default_factory=dict)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    replace_with_retry(tmp, path)


class DatasetStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.samples_dir = self.root / "samples"
        self.versions_dir = self.root / "versions"
        self._lock = threading.RLock()

    def ensure(self) -> None:
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)

    # ---- samples ---------------------------------------------------------------------------
    def add_sample(
        self,
        seq: LandmarkSequence,
        label: str,
        kind: SampleKind,
        signer_id: str,
        source: str = "studio",
        dominant_hand: str = "right",
        session_id: str | None = None,
        notes: str | None = None,
        extra: dict | None = None,
    ) -> SampleMeta:
        if kind not in ("static", "dynamic"):
            raise DatasetError("kind must be 'static' or 'dynamic'")
        if not SIGNER_RE.match(signer_id):
            raise DatasetError("signer_id must be 1-64 chars of letters, digits, _ . -")
        if dominant_hand not in ("right", "left"):
            raise DatasetError("dominant_hand must be 'right' or 'left'")
        n = len(seq)
        if n < MIN_FRAMES[kind]:
            raise DatasetError(f"{kind} sample needs at least {MIN_FRAMES[kind]} frames (got {n})")
        if n > MAX_FRAMES:
            raise DatasetError(f"sample too long: {n} frames (max {MAX_FRAMES})")
        hand_frames = seq.hand_frame_count()
        if hand_frames < max(2, int(0.5 * n)) and label != "_NONE":
            raise DatasetError(
                f"hands detected in only {hand_frames}/{n} frames; re-record with hands clearly visible"
            )
        self.ensure()
        sid = uuid.uuid4().hex
        blob = seq.to_npz_bytes()
        meta = SampleMeta(
            id=sid,
            label=label,
            kind=kind,
            signer_id=signer_id,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            n_frames=n,
            hand_frames=hand_frames,
            duration_ms=float(seq.timestamps[-1] - seq.timestamps[0]) if n else 0.0,
            source=source,
            dominant_hand=dominant_hand,
            session_id=session_id,
            notes=notes,
            sha256=hashlib.sha256(blob).hexdigest(),
            extra=extra or {},
        )
        with self._lock:
            _atomic_write(self.samples_dir / f"{sid}.npz", blob)
            _atomic_write(self.samples_dir / f"{sid}.json", json.dumps(asdict(meta), indent=1).encode())
        return meta

    def _check_id(self, sample_id: str) -> None:
        if not SAMPLE_ID_RE.match(sample_id):
            raise DatasetError("invalid sample id")

    def get_meta(self, sample_id: str) -> SampleMeta:
        self._check_id(sample_id)
        p = self.samples_dir / f"{sample_id}.json"
        if not p.exists():
            raise KeyError(sample_id)
        return SampleMeta(**json.loads(p.read_text(encoding="utf-8")))

    def load_sequence(self, sample_id: str, verify_hash: str | None = None) -> LandmarkSequence:
        self._check_id(sample_id)
        p = self.samples_dir / f"{sample_id}.npz"
        if not p.exists():
            raise KeyError(sample_id)
        blob = p.read_bytes()
        if verify_hash and hashlib.sha256(blob).hexdigest() != verify_hash:
            raise DatasetError(f"sample {sample_id} content changed since the dataset version was frozen")
        return LandmarkSequence.from_npz_bytes(blob)

    def list_samples(
        self,
        label: str | None = None,
        kind: str | None = None,
        signer_id: str | None = None,
    ) -> list[SampleMeta]:
        if not self.samples_dir.exists():
            return []
        out: list[SampleMeta] = []
        for p in self.samples_dir.glob("*.json"):
            try:
                m = SampleMeta(**json.loads(p.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, TypeError):
                continue
            if label and m.label != label:
                continue
            if kind and m.kind != kind:
                continue
            if signer_id and m.signer_id != signer_id:
                continue
            out.append(m)
        out.sort(key=lambda m: m.created_at)
        return out

    def delete_sample(self, sample_id: str) -> bool:
        self._check_id(sample_id)
        removed = False
        with self._lock:
            for ext in (".npz", ".json"):
                p = self.samples_dir / f"{sample_id}{ext}"
                if p.exists():
                    p.unlink()
                    removed = True
        return removed

    def delete_all(self, signer_id: str | None = None) -> int:
        n = 0
        for m in self.list_samples(signer_id=signer_id):
            n += int(self.delete_sample(m.id))
        return n

    def statistics(self) -> dict:
        samples = self.list_samples()
        per_label: dict[str, dict] = {}
        for m in samples:
            d = per_label.setdefault(m.label, {"static": 0, "dynamic": 0, "signers": set()})
            d[m.kind] += 1
            d["signers"].add(m.signer_id)
        counts = [d["static"] + d["dynamic"] for d in per_label.values()]
        imbalance = (max(counts) / max(min(counts), 1)) if counts else None
        return {
            "total_samples": len(samples),
            "by_kind": dict(Counter(m.kind for m in samples)),
            "signers": sorted({m.signer_id for m in samples}),
            "labels": {
                k: {"static": v["static"], "dynamic": v["dynamic"], "total": v["static"] + v["dynamic"],
                    "signers": sorted(v["signers"])}
                for k, v in sorted(per_label.items())
            },
            "imbalance_ratio": round(imbalance, 2) if imbalance else None,
            "versions": [v["version"] for v in self.list_versions()],
        }

    # ---- versions ----------------------------------------------------------------------
    def list_versions(self) -> list[dict]:
        if not self.versions_dir.exists():
            return []
        out = []
        for p in sorted(self.versions_dir.glob("v*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({k: d[k] for k in ("version", "created_at", "note", "n_samples", "label_counts")})
        return out

    def create_version(self, note: str = "", labels: Iterable[str] | None = None) -> dict:
        samples = self.list_samples()
        if labels is not None:
            allowed = set(labels)
            samples = [s for s in samples if s.label in allowed]
        if not samples:
            raise DatasetError("cannot create a dataset version with no samples")
        with self._lock:
            self.ensure()
            existing = sorted(self.versions_dir.glob("v*.json"))
            num = int(existing[-1].stem[1:]) + 1 if existing else 1
            version = f"v{num:04d}"
            manifest = {
                "version": version,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": note,
                "n_samples": len(samples),
                "label_counts": dict(Counter(f"{s.label}:{s.kind}" for s in samples)),
                "samples": [asdict(s) for s in samples],
            }
            _atomic_write(self.versions_dir / f"{version}.json", json.dumps(manifest, indent=1).encode())
        return manifest

    def load_version(self, version: str) -> dict:
        if version == "latest":
            vs = self.list_versions()
            if not vs:
                raise DatasetError("no dataset versions exist yet; create one first")
            version = vs[-1]["version"]
        if not VERSION_RE.match(version):
            raise DatasetError("invalid dataset version id")
        p = self.versions_dir / f"{version}.json"
        if not p.exists():
            raise DatasetError(f"dataset version {version} not found")
        return json.loads(p.read_text(encoding="utf-8"))
