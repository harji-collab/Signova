from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field

from .common import APIModel, LandmarkFrameIn

PredictionStatus = Literal["accepted", "uncertain", "unknown", "no_hands", "model_unavailable"]
ModelKind = Literal["static", "dynamic"]


class Alternative(APIModel):
    gloss: str
    probability: float


class PredictRequest(APIModel):
    frames: list[LandmarkFrameIn] = Field(min_length=1, max_length=300)
    kind: Literal["static", "dynamic", "auto"] = "auto"
    user_id: Optional[str] = Field(default=None, max_length=64)
    camera_aspect: Optional[float] = Field(default=None, gt=0.2, lt=5.0,
                                           description="camera frame width/height; default SIGNOVA_CAMERA_ASPECT")


class PredictionOut(APIModel):
    status: PredictionStatus
    gloss: Optional[str] = None
    confidence: Optional[float] = Field(default=None, description="temperature-calibrated probability of top class")
    margin: Optional[float] = None
    alternatives: list[Alternative] = Field(default_factory=list)
    model_kind: Optional[ModelKind] = None
    model_id: Optional[str] = None
    reason: str = ""
    latency_ms: Optional[float] = None


# ---- model registry ----------------------------------------------------------------------
class ModelMetricsSummary(APIModel):
    accuracy: Optional[float] = None
    macro_f1: Optional[float] = None
    macro_precision: Optional[float] = None
    macro_recall: Optional[float] = None
    signer_independent: Optional[bool] = None
    test_samples: Optional[int] = None


class ModelVersionOut(APIModel):
    id: str
    kind: ModelKind
    version: int
    status: Literal["candidate", "deployed", "archived", "failed"]
    created_at: str
    dataset_version: str
    labels: list[str]
    feature_fingerprint: str
    onnx_size_bytes: Optional[int] = None
    latency_ms_mean: Optional[float] = None
    temperature: Optional[float] = None
    metrics: ModelMetricsSummary = Field(default_factory=ModelMetricsSummary)
    deployed_at: Optional[str] = None
    notes: str = ""
    source: Optional[Literal["samples", "images"]] = None
    image_dataset: Optional[str] = None


class ModelKindState(APIModel):
    kind: ModelKind
    state: Literal["deployed", "untrained", "load_error"]
    deployed: Optional[ModelVersionOut] = None
    detail: str = ""
    setup_steps: list[str] = Field(default_factory=list)


class ModelsResponse(APIModel):
    static: ModelKindState
    dynamic: ModelKindState
    versions: list[ModelVersionOut]


class DeployRequest(APIModel):
    confirm: bool = Field(description="must be true: deployment is always an explicit user action")
    notes: str = ""


# ---- WebSocket messages (documented in docs/API_CONTRACT.md) ----------------------------
class BufferToken(APIModel):
    id: str
    gloss: str
    source: Literal["recognized", "confirmed", "corrected", "typed"]
    confidence: Optional[float] = None
    created_at: float
    kind: Literal["sign", "letter", "digit", "space"] = "sign"
    display: str = Field(default="", description="character for letter/digit tokens, the gloss for word signs")


class BufferSnapshot(APIModel):
    tokens: list[BufferToken]
    text_preview: str
    can_undo: bool


class Candidate(APIModel):
    id: str
    status: Literal["uncertain"]
    gloss: str
    confidence: float
    alternatives: list[Alternative]
    model_kind: ModelKind
    created_at: float


class TrackingStatus(APIModel):
    state: Literal["no_hands", "tracking", "holding", "moving", "resting"]
    hands: list[Literal["left", "right"]]
    fps: float
    frames_received: int
    frames_dropped: int
    inference_count: int
    models: dict[str, Any]
