"""Sign asset registry: licensed / user-provided sign videos, animations and images.

Only assets with validation_status == "validated" are ever played as signs. Everything else
falls back to clearly labelled text. SIGNOVA never synthesizes a sign animation.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from sqlalchemy import select

from ml.vocabulary import Vocabulary

from ..core.errors import AppError, NotFoundError
from ..db.database import Database
from ..db.models import SignAsset

log = logging.getLogger("signova.assets")

MEDIA_PREFIX = "/media/signs"
ALLOWED_EXT = {
    ".mp4": "video", ".webm": "video", ".gif": "animation", ".webp": "animation",
    ".png": "image", ".jpg": "image", ".jpeg": "image",
}
MAX_ASSET_BYTES = 50 * 1024 * 1024
DEFAULT_SIGN_MS = 1500
DEFAULT_LETTER_MS = 700
FINGERSPELL_PREFIX = "FS_"  # fingerspelling letter assets use glosses FS_A .. FS_Z
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def asset_out(a: SignAsset) -> dict:
    return {
        "id": a.id, "gloss": a.gloss, "sign_language": a.sign_language, "asset_type": a.asset_type,
        "url": f"{MEDIA_PREFIX}/{a.path}", "source": a.source, "license": a.license,
        "attribution": a.attribution, "duration_ms": a.duration_ms,
        "validation_status": a.validation_status, "validated_by": a.validated_by,
        "validated_at": a.validated_at.isoformat() if a.validated_at else None, "notes": a.notes,
    }


class AssetService:
    def __init__(self, db: Database, assets_dir: Path, vocabulary: Vocabulary):
        self.db = db
        self.assets_dir = Path(assets_dir)
        self.vocabulary = vocabulary

    # ---- manifest sync ------------------------------------------------------------------------
    def sync_manifest(self) -> dict:
        """Upsert assets declared in assets/signs/manifest.json (files must exist)."""
        path = self.assets_dir / "manifest.json"
        if not path.exists():
            return {"synced": 0, "skipped": 0, "errors": []}
        data = json.loads(path.read_text(encoding="utf-8"))
        synced, skipped, errors = 0, 0, []
        with self.db.session() as s:
            for i, item in enumerate(data.get("assets", [])):
                try:
                    rel = str(item["path"]).replace("\\", "/")
                    full = (self.assets_dir / rel).resolve()
                    if self.assets_dir.resolve() not in full.parents or not full.exists():
                        raise ValueError(f"file not found inside assets dir: {rel}")
                    for key in ("gloss", "source", "license"):
                        if not item.get(key):
                            raise ValueError(f"'{key}' is required")
                    status = item.get("validation_status", "pending")
                    if status == "validated" and not item.get("validated_by"):
                        raise ValueError("validated assets need 'validated_by'")
                    existing = s.scalar(select(SignAsset).where(SignAsset.path == rel))
                    a = existing or SignAsset(path=rel)
                    a.gloss = item["gloss"]
                    a.asset_type = item.get("asset_type") or ALLOWED_EXT.get(full.suffix.lower(), "video")
                    a.source, a.license = item["source"], item["license"]
                    a.attribution = item.get("attribution", "")
                    a.duration_ms = item.get("duration_ms")
                    a.validation_status = status
                    a.validated_by = item.get("validated_by")
                    a.validated_at = datetime.now(timezone.utc) if status == "validated" else None
                    a.notes = item.get("notes", "")
                    if existing is None:
                        s.add(a)
                    synced += 1
                except (KeyError, ValueError) as exc:
                    skipped += 1
                    errors.append(f"manifest entry {i}: {exc}")
        for e in errors:
            log.warning("asset manifest: %s", e)
        return {"synced": synced, "skipped": skipped, "errors": errors}

    # ---- queries --------------------------------------------------------------------------------
    def list(self, gloss: str | None = None, status: str | None = None) -> list[SignAsset]:
        with self.db.session() as s:
            q = select(SignAsset)
            if gloss:
                q = q.where(SignAsset.gloss == gloss)
            if status:
                q = q.where(SignAsset.validation_status == status)
            return list(s.scalars(q.order_by(SignAsset.gloss, SignAsset.created_at)))

    def validated_map(self, glosses: Iterable[str]) -> dict[str, SignAsset]:
        wanted = set(glosses)
        out: dict[str, SignAsset] = {}
        for a in self.list(status="validated"):
            if a.gloss in wanted and a.gloss not in out:
                out[a.gloss] = a
        return out

    def fingerspelling_available(self) -> bool:
        got = self.validated_map(FINGERSPELL_PREFIX + c for c in LETTERS)
        return len(got) == len(LETTERS)

    def counts_by_gloss(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for a in self.list(status="validated"):
            out[a.gloss] = out.get(a.gloss, 0) + 1
        return out

    # ---- mutations ------------------------------------------------------------------------------
    def upload(self, filename: str, data: bytes, gloss: str, source: str, license: str,
               attribution: str = "", duration_ms: int | None = None, notes: str = "") -> SignAsset:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise AppError(f"unsupported file type {ext}; allowed: {sorted(ALLOWED_EXT)}", code="UNSUPPORTED_MEDIA")
        if len(data) > MAX_ASSET_BYTES:
            raise AppError("asset file too large (max 50 MB)", code="PAYLOAD_TOO_LARGE", status_code=413)
        if not data:
            raise AppError("empty file", code="INVALID_FILE")
        is_letter = gloss.startswith(FINGERSPELL_PREFIX) and gloss[len(FINGERSPELL_PREFIX):] in LETTERS
        if not is_letter and self.vocabulary.get(gloss) is None:
            raise AppError(f"gloss {gloss} is not in the vocabulary", code="UNKNOWN_GLOSS")
        rel = f"uploads/{_SAFE.sub('_', gloss)}/{uuid.uuid4().hex[:12]}{ext}"
        dest = self.assets_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        with self.db.session() as s:
            a = SignAsset(gloss=gloss, asset_type=ALLOWED_EXT[ext], path=rel, source=source, license=license,
                          attribution=attribution, duration_ms=duration_ms, validation_status="pending", notes=notes)
            s.add(a)
            s.flush()
            return a

    def set_validation(self, asset_id: str, status: str, validated_by: str, notes: str = "") -> SignAsset:
        with self.db.session() as s:
            a = s.get(SignAsset, asset_id)
            if a is None:
                raise NotFoundError(f"asset {asset_id} not found")
            a.validation_status = status
            a.validated_by = validated_by
            a.validated_at = datetime.now(timezone.utc)
            if notes:
                a.notes = notes
            s.flush()
            return a

    def delete(self, asset_id: str) -> None:
        with self.db.session() as s:
            a = s.get(SignAsset, asset_id)
            if a is None:
                raise NotFoundError(f"asset {asset_id} not found")
            if a.path.startswith("uploads/"):
                p = self.assets_dir / a.path
                if p.exists():
                    p.unlink()
            s.delete(a)

    # ---- playback plan ------------------------------------------------------------------------
    def playback_plan(self, tokens: list[dict], language: str) -> dict:
        """tokens: [{"source_text", "gloss"|None, "kind": "sign"|"fingerspell"|"text_fallback"}]"""
        glosses = [t["gloss"] for t in tokens if t.get("gloss")]
        assets = self.validated_map(glosses)
        fs_assets = self.validated_map(FINGERSPELL_PREFIX + c for c in LETTERS)
        fs_ok = len(fs_assets) == len(LETTERS)
        items: list[dict] = []

        def add(**kw):
            kw["index"] = len(items)
            items.append(kw)

        for t in tokens:
            g = t.get("gloss")
            src = t["source_text"]
            if g and g in assets:
                a = assets[g]
                add(kind="sign", gloss=g, label=g, source_text=src, asset_id=a.id,
                    asset_url=f"{MEDIA_PREFIX}/{a.path}", asset_type=a.asset_type,
                    duration_ms=a.duration_ms or DEFAULT_SIGN_MS, attribution=a.attribution, license=a.license,
                    notice=None)
            elif g:
                entry = self.vocabulary.get(g)
                label = entry.english if entry else g
                add(kind="text_fallback", gloss=g, label=label, source_text=src, duration_ms=DEFAULT_SIGN_MS,
                    notice=f"No validated sign video for {g} yet - showing text, not a sign.")
            else:
                word = re.sub(r"[^A-Za-z]", "", src).upper()
                if fs_ok and word and language == "en" and len(word) <= 15:
                    for ch in word:
                        a = fs_assets[FINGERSPELL_PREFIX + ch]
                        add(kind="fingerspell_letter", gloss=FINGERSPELL_PREFIX + ch, label=ch, source_text=src,
                            asset_id=a.id, asset_url=f"{MEDIA_PREFIX}/{a.path}", asset_type=a.asset_type,
                            duration_ms=a.duration_ms or DEFAULT_LETTER_MS, attribution=a.attribution,
                            license=a.license, notice=f"Fingerspelled: '{src}' is not in the sign vocabulary.")
                else:
                    add(kind="text_fallback", gloss=None, label=src, source_text=src, duration_ms=DEFAULT_SIGN_MS,
                        notice=f"'{src}' is not in the supported sign vocabulary - shown as text only.")
        total = sum(i["duration_ms"] for i in items)
        return {"items": items, "total_duration_ms": total,
                "has_fallbacks": any(i["kind"] != "sign" for i in items)}
