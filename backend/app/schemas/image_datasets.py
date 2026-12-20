from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field

from .common import APIModel

ImportStatus = Literal["running", "succeeded", "failed", "cancelled", "interrupted"]


class ImageImportRequest(APIModel):
    root_path: str = Field(min_length=3, max_length=1024,
                           description="absolute path of a folder on this computer with one sub-folder per sign "
                                       "(optionally <sign>/<signer>/ sub-folders or a signers.csv)")
    name: Optional[str] = Field(default=None, max_length=80)
    mapping: dict[str, str] = Field(default_factory=dict,
                                    description="explicit folder name -> Sign Dictionary gloss overrides")
    add_missing_signs: bool = Field(
        default=False, description="add folders that match no Sign Dictionary entry as UNVALIDATED entries "
                                   "(validate them in the Sign Dictionary before training)")
    min_detection_confidence: float = Field(default=0.3, ge=0.05, le=0.95)
    upscale_to: int = Field(default=0, ge=0, le=2048, description="enlarge images smaller than this (0 = off)")
    split_strategy: Literal["auto", "signer", "sequence", "group"] = "auto"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    workers: Optional[int] = Field(default=None, ge=1, le=32)


class ImageClassOut(APIModel):
    folder: str
    gloss: Optional[str] = None
    english: Optional[str] = None
    mapping_source: Optional[str] = None
    usable: bool = False
    added_to_dictionary: bool = False
    reason: str = ""
    images: int = 0
    signer_dirs: list[str] = Field(default_factory=list)
    accepted_images: Optional[int] = None
    hands_detected: Optional[int] = None
    no_hand: Optional[int] = None
    incomplete: Optional[int] = None
    complete: Optional[int] = None
    two_hand_rate: Optional[float] = None
    hands: Optional[Literal["one", "two"]] = None
    signers: list[str] = Field(default_factory=list)
    split: dict[str, int] = Field(default_factory=dict)


class ImportProgress(APIModel):
    phase: str = "queued"  # queued|scanning|analyzing|extracting|splitting|reporting|done|failed
    message: str = ""
    done: int = 0
    total: int = 0
    percent: Optional[float] = None


class Readiness(APIModel):
    ready: bool
    trainable_labels: list[str]
    reasons: list[str]


class ImageDatasetOut(APIModel):
    id: str
    name: str
    root: str
    status: ImportStatus
    created_at: str
    finished_at: Optional[str] = None
    progress: ImportProgress
    settings: dict[str, Any] = Field(default_factory=dict)
    classes: list[ImageClassOut]
    unmapped_folders: list[str] = Field(default_factory=list)
    totals: dict[str, int] = Field(default_factory=dict)
    split: Optional[dict[str, Any]] = None
    warnings: list[str] = Field(default_factory=list)
    readiness: Readiness
    error: Optional[str] = None
    log_tail: list[str] = Field(default_factory=list)


class RejectedImageOut(APIModel):
    path: str
    folder: str
    gloss: str
    category: str
    severity: Literal["rejected", "flagged"]
    reason: str


class RejectedImagesResponse(APIModel):
    items: list[RejectedImageOut]
    total: int
    by_category: dict[str, int]
