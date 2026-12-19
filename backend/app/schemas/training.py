from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field

from .common import APIModel

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class TrainingStartRequest(APIModel):
    kind: Literal["static", "dynamic"]
    dataset_version: str = Field(
        default="new",
        description="'new' freezes a new dataset version from current samples; 'latest' or 'vNNNN' reuse one",
        pattern=r"^(new|latest|v\d{4})$",
    )
    epochs: int = Field(default=60, ge=1, le=500)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    learning_rate: float = Field(default=1e-3, gt=0, le=1.0)
    batch_size: int = Field(default=64, ge=4, le=1024)
    augment: bool = True
    augment_copies: int = Field(default=4, ge=0, le=20)
    min_samples_per_class: int = Field(default=10, ge=2, le=1000)
    device: Literal["cpu", "cuda", "auto"] = "auto"


class EpochRecord(APIModel):
    epoch: int
    train_loss: float
    val_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None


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
