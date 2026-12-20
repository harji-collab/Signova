"""Schemas for speech, sign assets, vocabulary, feedback, users, adaptation and privacy."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field

from .common import APIModel, LandmarkFrameIn, LanguageCode


# ---- speech ---------------------------------------------------------------------------------
class TranscriptSegment(APIModel):
    start: float
    end: float
    text: str


class TranscriptionResponse(APIModel):
    text: str
    language: Optional[str] = None
    language_probability: Optional[float] = None
    duration_s: float
    segments: list[TranscriptSegment]
    model: str
    device: str
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float


class SynthesizeRequest(APIModel):
    text: str = Field(min_length=1, max_length=1000)
    language: LanguageCode = "en"


# ---- vocabulary ----------------------------------------------------------------------------
class ValidationRecordOut(APIModel):
    status: Literal["unvalidated", "validated", "rejected"]
    validated_by: Optional[str] = None
    reference: Optional[str] = None
    validated_at: Optional[str] = None
    notes: Optional[str] = None


class VocabularyEntryOut(APIModel):
    gloss: str
    english: str
    tamil: Optional[str] = None
    english_synonyms: list[str]
    tamil_synonyms: list[str]
    category: Optional[str] = None
    motion: Optional[Literal["static", "dynamic"]] = None
    hands: Optional[Literal["one", "two"]] = None
    uses_face: Optional[bool] = None
    speech: Optional[str] = None
    validation: ValidationRecordOut
    usable: bool
    sample_count: int = 0
    validated_asset_count: int = 0


class VocabularyResponse(APIModel):
    name: str
    sign_language: str
    version: int
    notice: str
    strict_mode: bool
    summary: dict[str, Any]
    entries: list[VocabularyEntryOut]


class ValidateSignRequest(APIModel):
    status: Literal["validated", "unvalidated", "rejected"]
    validated_by: Optional[str] = Field(default=None, max_length=120)
    reference: Optional[str] = Field(default=None, max_length=500)
    notes: Optional[str] = Field(default=None, max_length=1000)
    motion: Optional[Literal["static", "dynamic"]] = None
    hands: Optional[Literal["one", "two"]] = None
    uses_face: Optional[bool] = None


class AddSignRequest(APIModel):
    gloss: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,39}$")
    english: str = Field(min_length=1, max_length=80)
    tamil: Optional[str] = Field(default=None, max_length=80)
    english_synonyms: list[str] = Field(default_factory=list)
    tamil_synonyms: list[str] = Field(default_factory=list)
    category: Optional[str] = None
    speech: Optional[str] = Field(default=None, max_length=120,
                                  description="Exact English speech output once the sign is validated")


# ---- sign assets --------------------------------------------------------------------------
AssetType = Literal["video", "animation", "image", "image_sequence"]


class SignAssetOut(APIModel):
    id: str
    gloss: str
    sign_language: str
    asset_type: str
    url: str
    source: str
    license: str
    attribution: str
    duration_ms: Optional[int] = None
    validation_status: Literal["pending", "validated", "rejected"]
    validated_by: Optional[str] = None
    validated_at: Optional[str] = None
    notes: str = ""


class SignAssetListResponse(APIModel):
    assets: list[SignAssetOut]
    total: int
    fingerspelling_available: bool


class AssetValidationRequest(APIModel):
    status: Literal["validated", "rejected", "pending"]
    validated_by: str = Field(min_length=1, max_length=120)
    notes: str = Field(default="", max_length=1000)


# ---- feedback / review queue --------------------------------------------------------------
class FeedbackCreate(APIModel):
    user_id: str = Field(default="local", max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    kind: Literal["gesture_label", "language"]
    predicted: Optional[str] = Field(default=None, max_length=2000)
    corrected: str = Field(min_length=1, max_length=2000)
    context: Optional[dict[str, Any]] = None
    frames: Optional[list[LandmarkFrameIn]] = Field(default=None, max_length=300)
    sample_kind: Optional[Literal["static", "dynamic"]] = None
    consent_training: bool = False
    consent_adaptation: bool = False


class FeedbackOut(APIModel):
    id: str
    user_id: str
    kind: str
    predicted: Optional[str] = None
    corrected: str
    context: Optional[dict[str, Any]] = None
    sample_kind: Optional[str] = None
    has_landmarks: bool
    consent_training: bool
    consent_adaptation: bool
    status: Literal["pending", "approved", "rejected"]
    review_note: str = ""
    resulting_sample_id: Optional[str] = None
    created_at: str
    reviewed_at: Optional[str] = None


class FeedbackListResponse(APIModel):
    items: list[FeedbackOut]
    total: int


class ReviewDecision(APIModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=1000)
    label_override: Optional[str] = Field(default=None, max_length=40)
    signer_id: Optional[str] = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")


# ---- users / personalization -------------------------------------------------------------
class UserProfileOut(APIModel):
    id: str
    display_name: str
    dominant_hand: Literal["right", "left"]
    preferred_language: LanguageCode
    threshold_offset: float
    favorite_glosses: list[str]
    hidden_glosses: list[str]
    calibration: Optional[dict[str, Any]] = None
    consent_store_corrections: bool
    consent_training_samples: bool
    consent_adaptation_examples: bool
    consent_external_upload: bool


class UserProfileUpdate(APIModel):
    display_name: Optional[str] = Field(default=None, max_length=120)
    dominant_hand: Optional[Literal["right", "left"]] = None
    preferred_language: Optional[LanguageCode] = None
    threshold_offset: Optional[float] = Field(default=None, ge=-0.2, le=0.2)
    favorite_glosses: Optional[list[str]] = None
    hidden_glosses: Optional[list[str]] = None
    consent_store_corrections: Optional[bool] = None
    consent_training_samples: Optional[bool] = None
    consent_adaptation_examples: Optional[bool] = None
    consent_external_upload: Optional[bool] = None


class CalibrationRequest(APIModel):
    frames: list[LandmarkFrameIn] = Field(min_length=10, max_length=300,
                                          description="2-5 s of the user resting hands in their neutral position")


# ---- adaptation (Adaption Labs) ---------------------------------------------------------
class ProviderCapability(APIModel):
    name: str
    supported: bool
    sdk_method: Optional[str] = None
    notes: str = ""


class AdaptationJobOut(APIModel):
    id: str
    provider: str
    operation: str
    remote_id: Optional[str] = None
    status: str
    request: dict[str, Any]
    response: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str


class AdaptationStatusResponse(APIModel):
    provider: str = "adaption_labs"
    state: Literal["disabled", "not_configured", "sdk_missing", "ready", "error"]
    message: str
    sdk_installed: bool
    sdk_version: Optional[str] = None
    setup_steps: list[str]
    capabilities: list[ProviderCapability]
    examples: dict[str, int]
    jobs: list[AdaptationJobOut]


class LanguageExampleCreate(APIModel):
    gloss_sequence: list[str] = Field(min_length=1, max_length=64)
    target_language: LanguageCode = "en"
    text: str = Field(min_length=1, max_length=1000)
    split: Literal["train", "heldout"] = "train"


class AdaptationUploadRequest(APIModel):
    confirm_external_upload: bool = Field(description="must be true: data leaves this machine")
    run_adapt: bool = False
    estimate_only: bool = True
    deduplication: bool = True
    prompt_rephrase: bool = False


class LanguageEvalRequest(APIModel):
    base_model: str = Field(min_length=1, max_length=120, description="Ollama model tag of the base model")
    adapted_model: Optional[str] = Field(default=None, max_length=120,
                                         description="Ollama model tag of the adapted model, if served locally")
    target_language: LanguageCode = "en"
    max_examples: int = Field(default=50, ge=1, le=500)


# ---- privacy --------------------------------------------------------------------------------
class PrivacySummaryResponse(APIModel):
    stores_camera_frames: bool = False
    stores_audio: bool = False
    data_locations: dict[str, str]
    counts: dict[str, int]
    external_services: dict[str, str]


class DeleteDataRequest(APIModel):
    scope: Literal["all", "samples", "feedback", "profiles", "language_examples", "adaptation_jobs", "models"]
    user_id: Optional[str] = Field(default=None, max_length=64)
    confirm: Literal["DELETE"]
