from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field, model_validator

from .common import APIModel

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class TrainingStartRequest(APIModel):
    kind: Literal["static", "dynamic"]
    source: Literal["samples", "images"] = Field(
        default="samples",
        description="'samples': recorded landmark samples (static MLP or dynamic GRU); "
                    "'images': an imported image dataset (static MLP only, see /api/datasets/images)")
    image_dataset: Optional[str] = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]{0,47}$",
                                         description="imported image dataset id (source='images')")
    dataset_version: str = Field(
        default="new",
        description="'new' freezes a new dataset version from current samples; 'latest' or 'vNNNN' reuse one",
        pattern=r"^(new|latest|v\d{4})$",
    )
    epochs: int = Field(default=60, ge=1, le=500)
    patience: int = Field(default=15, ge=1, le=200,
                          description="early stopping: stop after this many epochs without validation-loss improvement")
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    learning_rate: float = Field(default=1e-3, gt=0, le=1.0)
    batch_size: int = Field(default=64, ge=4, le=1024)
    augment: bool = True
    augment_copies: int = Field(default=4, ge=0, le=20)
    min_samples_per_class: int = Field(default=10, ge=2, le=1000)
    device: Literal["cpu", "cuda", "auto"] = "auto"

    @model_validator(mode="after")
    def _images_need_dataset(self) -> "TrainingStartRequest":
        if self.source == "images":
            if self.kind != "static":
                raise ValueError("image datasets train the static (handshape) MLP: use kind='static'")
            if not self.image_dataset:
                raise ValueError("image_dataset is required when source='images'")
        return self


class EpochRecord(APIModel):
    epoch: int
    train_loss: float
    val_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None
    val_macro_precision: Optional[float] = None
    val_macro_recall: Optional[float] = None
    val_macro_f1: Optional[float] = None
    val_none_recall: Optional[float] = None  # share of real one-hand detections rejected as _NONE


class TrainingProgress(APIModel):
    phase: str = "queued"  # queued|loading|training|calibrating|evaluating|exporting|done|failed
    epoch: int = 0
    epochs: int = 0
    message: str = ""
    history: list[EpochRecord] = Field(default_factory=list)
    best_val_accuracy: Optional[float] = None


class TrainingJobOut(APIModel):
    id: str
    kind: Literal["static", "dynamic"]
    dataset_version: str
    status: JobStatus
    params: dict[str, Any]
    created_at: str
    finished_at: Optional[str] = None
    model_id: Optional[str] = None
    error: Optional[str] = None
    progress: TrainingProgress = Field(default_factory=TrainingProgress)
    log_tail: list[str] = Field(default_factory=list)


class TrainingStatusResponse(APIModel):
    active: Optional[TrainingJobOut] = None
    recent: list[TrainingJobOut]


class PerClassMetric(APIModel):
    label: str
    precision: float
    recall: float
    f1: float
    support: int


class ConfusionMatrix(APIModel):
    labels: list[str]
    matrix: list[list[int]]


class LatencyStats(APIModel):
    mean: float
    p50: float
    p95: float
    runs: int
    provider: str


class EvaluationMetricsResponse(APIModel):
    model_id: str
    kind: Literal["static", "dynamic"]
    dataset_version: str
    generated_at: str
    split: dict[str, Any]
    metrics: dict[str, Optional[float]]
    per_class: list[PerClassMetric]
    confusion_matrix: ConfusionMatrix
    model_size_bytes: int
    latency_ms: LatencyStats
    comparison: Optional[dict[str, Any]] = None
    warnings: list[str] = Field(default_factory=list)
    training_history: list[EpochRecord] = Field(default_factory=list)
    training_seconds: Optional[float] = None
    live_decision_rule: Optional[dict[str, Any]] = Field(
        default=None, description="what the live accept/uncertain/reject rule (+ unknown-sign gate) does on test data")
    external_domain_shift: Optional[dict[str, Any]] = Field(
        default=None, description="other-source images: the external_dev half only; the sealed half is evaluated "
                                  "exclusively by `ml.evaluation.external_audit --final`")
    incomplete_two_hand_detections: Optional[dict[str, Any]] = Field(
        default=None, description="real test images with one hand of a two-handed sign: the live rule should reject them")
    robustness: Optional[dict[str, Any]] = Field(
        default=None, description="accuracy and unknown-sign-gate acceptance on mirrored / re-viewed test landmarks")
    recorded_signers: Optional[dict[str, Any]] = Field(
        default=None, description="signer-independent check on recorded Training Studio samples of the same signs")
    unknown_sign_rejection: Optional[dict[str, Any]] = None
    augmentation: Optional[dict[str, Any]] = None
    excluded_classes: list[str] = Field(default_factory=list)
