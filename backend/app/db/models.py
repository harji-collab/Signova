"""SQLite tables for application state (landmark datasets and model weights live on disk)."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return uuid.uuid4().hex


class UserProfile(Base):
    """Local user profile. SIGNOVA is single-machine/offline; there is no remote account."""

    __tablename__ = "user_profiles"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(120), default="")
    dominant_hand: Mapped[str] = mapped_column(String(8), default="right")
    preferred_language: Mapped[str] = mapped_column(String(8), default="en")
    threshold_offset: Mapped[float] = mapped_column(Float, default=0.0)
    favorite_glosses: Mapped[list] = mapped_column(JSON, default=list)
    hidden_glosses: Mapped[list] = mapped_column(JSON, default=list)
    calibration: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    # explicit consents (all default OFF)
    consent_store_corrections: Mapped[bool] = mapped_column(Boolean, default=False)
    consent_training_samples: Mapped[bool] = mapped_column(Boolean, default=False)
    consent_adaptation_examples: Mapped[bool] = mapped_column(Boolean, default=False)
    consent_external_upload: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class SignAsset(Base):
    __tablename__ = "sign_assets"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    gloss: Mapped[str] = mapped_column(String(48), index=True)
    sign_language: Mapped[str] = mapped_column(String(16), default="ISL")
    asset_type: Mapped[str] = mapped_column(String(24))  # video | animation | image | image_sequence
    path: Mapped[str] = mapped_column(String(512), unique=True)  # relative to assets dir
    source: Mapped[str] = mapped_column(String(512))
    license: Mapped[str] = mapped_column(String(256))
    attribution: Mapped[str] = mapped_column(String(512), default="")
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    validation_status: Mapped[str] = mapped_column(String(16), default="pending")  # pending|validated|rejected
    validated_by: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    validated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class FeedbackItem(Base):
    """User corrections. Enters the review queue; never used for training until approved."""

    __tablename__ = "feedback_items"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    kind: Mapped[str] = mapped_column(String(24))  # gesture_label | language
    predicted: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    corrected: Mapped[str] = mapped_column(Text)
    context: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    sample_kind: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    landmarks_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    consent_training: Mapped[bool] = mapped_column(Boolean, default=False)
    consent_adaptation: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)  # pending|approved|rejected
    review_note: Mapped[str] = mapped_column(Text, default="")
    resulting_sample_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class LanguageExample(Base):
    """Gloss -> natural-language pairs (consented corrections or curated) for LLM adaptation."""

    __tablename__ = "language_examples"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    gloss_sequence: Mapped[list] = mapped_column(JSON)
    target_language: Mapped[str] = mapped_column(String(8))
    text: Mapped[str] = mapped_column(Text)
    origin: Mapped[str] = mapped_column(String(24))  # correction | curated | synthetic
    split: Mapped[str] = mapped_column(String(16), default="train")  # train | heldout
    user_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    consent: Mapped[bool] = mapped_column(Boolean, default=False)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class TrainingJob(Base):
    __tablename__ = "training_jobs"
    id: Mapped[str] = mapped_column(String(48), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))  # static | dynamic
    dataset_version: Mapped[str] = mapped_column(String(16))
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|succeeded|failed|cancelled
    model_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class AdaptationJob(Base):
    __tablename__ = "adaptation_jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    provider: Mapped[str] = mapped_column(String(32), default="adaption_labs")
    operation: Mapped[str] = mapped_column(String(32))  # upload | adapt | evaluate | finetune
    remote_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="created")
    request: Mapped[dict] = mapped_column(JSON, default=dict)
    response: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
