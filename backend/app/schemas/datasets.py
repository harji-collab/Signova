from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field

from .common import APIModel, LandmarkFrameIn

SampleKind = Literal["static", "dynamic"]


class SampleCreateRequest(APIModel):
    label: str = Field(min_length=1, max_length=40)
    kind: SampleKind
    signer_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    frames: list[LandmarkFrameIn] = Field(min_length=3, max_length=300)
    dominant_hand: Literal["right", "left"] = "right"
    session_id: Optional[str] = Field(default=None, max_length=64)
    notes: Optional[str] = Field(default=None, max_length=500)


class SampleOut(APIModel):
    id: str
    label: str
    kind: SampleKind
    signer_id: str
    created_at: str
    n_frames: int
    hand_frames: int
    duration_ms: float
    source: str
    dominant_hand: str
    session_id: Optional[str] = None
    notes: Optional[str] = None


class SampleListResponse(APIModel):
    samples: list[SampleOut]
    total: int


class SampleDetailResponse(APIModel):
    sample: SampleOut
    frames: list[dict[str, Any]] = Field(description="landmark frames for review/visualization")


class LabelStats(APIModel):
    static: int
    dynamic: int
    total: int
    signers: list[str]


class KindReadiness(APIModel):
    ready: bool
    trainable_labels: list[str]
    reasons: list[str]


class DatasetStatisticsResponse(APIModel):
    total_samples: int
    by_kind: dict[str, int]
    signers: list[str]
    labels: dict[str, LabelStats]
    imbalance_ratio: Optional[float] = None
    versions: list[str]
    readiness: dict[str, KindReadiness]
    warnings: list[str]
    min_samples_per_class: int


class DatasetVersionCreate(APIModel):
    note: str = Field(default="", max_length=500)
    labels: Optional[list[str]] = None


class DatasetVersionOut(APIModel):
    version: str
    created_at: str
    note: str
    n_samples: int
    label_counts: dict[str, int]
