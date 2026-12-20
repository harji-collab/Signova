"""Bulk image-dataset import (Training Studio). See backend/app/services/image_datasets.py."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query

from ..schemas.common import OkResponse
from ..schemas.image_datasets import ImageDatasetOut, ImageImportRequest, RejectedImagesResponse
from ..services.container import Services
from .deps import services

router = APIRouter(prefix="/api/datasets/images", tags=["image datasets"])


@router.post("/import", response_model=ImageDatasetOut, status_code=202,
             summary="Import a folder-per-sign image dataset (landmarks only; images are not copied)")
def start_import(req: ImageImportRequest, svc: Services = Depends(services)):
    return svc.image_datasets.start_import(req.model_dump())


@router.get("", response_model=list[ImageDatasetOut], summary="Imported image datasets, newest first")
def list_image_datasets(min_samples_per_class: int = Query(default=10, ge=2, le=1000),
                        svc: Services = Depends(services)):
    return svc.image_datasets.list(min_samples_per_class)


@router.get("/{dataset_id}", response_model=ImageDatasetOut,
            summary="Import progress, per-sign report, split and training readiness")
def get_image_dataset(dataset_id: str, min_samples_per_class: int = Query(default=10, ge=2, le=1000),
                      svc: Services = Depends(services)):
    return svc.image_datasets.get(dataset_id, min_samples_per_class)


@router.get("/{dataset_id}/rejected", response_model=RejectedImagesResponse,
            summary="Rejected images (invalid, duplicate, conflicting) and failed landmark detections")
def rejected_images(dataset_id: str, category: Optional[str] = Query(default=None, max_length=32),
                    limit: int = Query(default=100, ge=1, le=5000), offset: int = Query(default=0, ge=0),
                    svc: Services = Depends(services)):
    return svc.image_datasets.rejected(dataset_id, category, limit, offset)


@router.post("/{dataset_id}/cancel", response_model=ImageDatasetOut)
def cancel_import(dataset_id: str, svc: Services = Depends(services)):
    return svc.image_datasets.cancel(dataset_id)


@router.delete("/{dataset_id}", response_model=OkResponse,
               summary="Delete the derived landmarks/report (the source image folder is never touched)")
def delete_image_dataset(dataset_id: str, svc: Services = Depends(services)):
    svc.image_datasets.delete(dataset_id, training_dataset=svc.training.active_image_dataset())
    return {"ok": True, "message": "deleted derived data; source images untouched"}
