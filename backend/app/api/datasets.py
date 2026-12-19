from __future__ import annotations

from dataclasses import asdict
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query

from ml.datasets.store import DatasetError
from ml.preprocessing.landmarks import LandmarkSequence
from ml.vocabulary import NONE_LABEL

from ..core.errors import AppError, NotFoundError
from ..schemas.common import OkResponse
from ..schemas.datasets import (
    DatasetStatisticsResponse,
    DatasetVersionCreate,
    DatasetVersionOut,
    SampleCreateRequest,
    SampleDetailResponse,
    SampleListResponse,
    SampleOut,
)
from ..schemas.training import TrainingJobOut, TrainingStartRequest, TrainingStatusResponse
from ..services.container import Services
from .deps import services

router = APIRouter(prefix="/api", tags=["datasets"])


def _sample_out(m) -> SampleOut:
    d = asdict(m)
    return SampleOut(**{k: d[k] for k in SampleOut.model_fields})


@router.post("/datasets/samples", response_model=SampleOut, status_code=201,
             summary="Store one recorded landmark sample (no images/video)")
def create_sample(req: SampleCreateRequest, svc: Services = Depends(services)):
    if req.label != NONE_LABEL and not svc.vocabulary.is_usable(req.label):
        raise AppError(
            f"'{req.label}' is not a validated vocabulary sign. Validate it first "
            f"(POST /api/vocabulary/{req.label}/validation) or record the reserved '{NONE_LABEL}' class.",
            code="SIGN_NOT_VALIDATED", status_code=422)
    seq = LandmarkSequence.from_dicts([f.model_dump() for f in req.frames])
    try:
        meta = svc.datasets.add_sample(seq, req.label, req.kind, req.signer_id, source="studio",
                                       dominant_hand=req.dominant_hand, session_id=req.session_id, notes=req.notes)
    except DatasetError as exc:
        raise AppError(str(exc), code="INVALID_SAMPLE", status_code=422) from exc
    return _sample_out(meta)


@router.get("/datasets/samples", response_model=SampleListResponse)
def list_samples(
    label: Optional[str] = None,
    kind: Optional[Literal["static", "dynamic"]] = None,
    signer_id: Optional[str] = None,
    limit: int = Query(default=200, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    svc: Services = Depends(services),
):
    items = svc.datasets.list_samples(label=label, kind=kind, signer_id=signer_id)
    items.reverse()  # newest first
    return {"samples": [_sample_out(m) for m in items[offset:offset + limit]], "total": len(items)}


@router.get("/datasets/samples/{sample_id}", response_model=SampleDetailResponse,
            summary="Sample metadata + landmark frames for review")
def get_sample(sample_id: str, svc: Services = Depends(services)):
    try:
        meta = svc.datasets.get_meta(sample_id)
        seq = svc.datasets.load_sequence(sample_id)
    except (KeyError, DatasetError) as exc:
        raise NotFoundError(f"sample {sample_id} not found") from exc
    return {"sample": _sample_out(meta), "frames": [seq.frame(i).to_dict() for i in range(len(seq))]}


@router.delete("/datasets/samples/{sample_id}", response_model=OkResponse)
def delete_sample(sample_id: str, svc: Services = Depends(services)):
    try:
        ok = svc.datasets.delete_sample(sample_id)
    except DatasetError as exc:
        raise AppError(str(exc), code="VALIDATION_ERROR", status_code=422) from exc
    if not ok:
        raise NotFoundError(f"sample {sample_id} not found")
    return {"ok": True, "message": "deleted"}


@router.get("/datasets/statistics", response_model=DatasetStatisticsResponse,
            summary="Class balance, signers, versions and training readiness")
def statistics(min_samples_per_class: int = Query(default=10, ge=2, le=1000), svc: Services = Depends(services)):
    return svc.dataset_statistics(min_samples_per_class)


@router.get("/datasets/versions", response_model=list[DatasetVersionOut])
def list_versions(svc: Services = Depends(services)):
    return svc.datasets.list_versions()


@router.post("/datasets/versions", response_model=DatasetVersionOut, status_code=201,
             summary="Freeze an immutable dataset version from current samples")
def create_version(req: DatasetVersionCreate, svc: Services = Depends(services)):
    try:
        m = svc.datasets.create_version(req.note, req.labels)
    except DatasetError as exc:
        raise AppError(str(exc), code="DATASET_ERROR") from exc
    return {k: m[k] for k in DatasetVersionOut.model_fields}


# ---- training -----------------------------------------------------------------------------------
@router.post("/training/start", response_model=TrainingJobOut, status_code=202, tags=["training"],
             summary="Start a training job (never deploys automatically)")
def start_training(req: TrainingStartRequest, svc: Services = Depends(services)):
    return svc.training.start(req.model_dump())


@router.get("/training/status", response_model=TrainingStatusResponse, tags=["training"])
def training_status(svc: Services = Depends(services)):
    return svc.training.status()


@router.get("/training/jobs/{job_id}", response_model=TrainingJobOut, tags=["training"])
def training_job(job_id: str, svc: Services = Depends(services)):
    return svc.training.get(job_id)


@router.post("/training/cancel", response_model=TrainingJobOut, tags=["training"])
def cancel_training(svc: Services = Depends(services)):
    return svc.training.cancel()
