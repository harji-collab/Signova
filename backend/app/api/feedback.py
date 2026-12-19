from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query

from ..core.errors import AppError
from ..schemas.misc import (
    AdaptationJobOut,
    AdaptationStatusResponse,
    AdaptationUploadRequest,
    FeedbackCreate,
    FeedbackListResponse,
    FeedbackOut,
    LanguageEvalRequest,
    LanguageExampleCreate,
    ReviewDecision,
)
from ..services.container import Services
from .deps import services

router = APIRouter(prefix="/api")


# ---- feedback & review queue -------------------------------------------------------------------
@router.post("/feedback", status_code=201, tags=["personalization"],
             summary="Submit a correction (enters the review queue; never auto-trains)")
def create_feedback(req: FeedbackCreate, svc: Services = Depends(services)):
    data = req.model_dump()
    if data.get("frames"):
        data["frames"] = [f for f in data["frames"]]
    return svc.feedback.create(data)


@router.get("/feedback", response_model=FeedbackListResponse, tags=["personalization"])
def list_feedback(status: Optional[Literal["pending", "approved", "rejected"]] = None,
                  kind: Optional[Literal["gesture_label", "language"]] = None,
                  limit: int = Query(default=100, ge=1, le=1000),
                  svc: Services = Depends(services)):
    items, total = svc.feedback.list(status, kind, limit)
    return {"items": items, "total": total}


@router.post("/feedback/{item_id}/review", response_model=FeedbackOut, tags=["personalization"],
             summary="Approve (adds sample/example) or reject a queued correction")
def review_feedback(item_id: str, req: ReviewDecision, svc: Services = Depends(services)):
    return svc.feedback.review(item_id, req.model_dump())


# ---- adaptation (Adaption Labs + local quality pipeline) ----------------------------------------
@router.get("/adaptation/status", response_model=AdaptationStatusResponse, tags=["adaptation"])
def adaptation_status(svc: Services = Depends(services)):
    return svc.adaptation.status()


@router.post("/adaptation/examples", status_code=201, tags=["adaptation"],
             summary="Add a curated gloss->text example (deduplicated; train or held-out)")
def add_example(req: LanguageExampleCreate, svc: Services = Depends(services)):
    res = svc.feedback.add_example(req.gloss_sequence, req.target_language, req.text, origin="curated",
                                   user_id=None, consent=True, split=req.split)
    if res is None:
        raise AppError("duplicate example", code="DUPLICATE", status_code=409)
    return res


@router.get("/adaptation/examples", tags=["adaptation"])
def list_examples(split: Optional[Literal["train", "heldout"]] = None, svc: Services = Depends(services)):
    return {"examples": [
        {"id": e.id, "gloss_sequence": e.gloss_sequence, "target_language": e.target_language, "text": e.text,
         "origin": e.origin, "split": e.split, "consent": e.consent, "created_at": e.created_at.isoformat()}
        for e in svc.feedback.list_examples(split)], "counts": svc.feedback.example_counts()}


@router.post("/adaptation/datasets/export", tags=["adaptation"],
             summary="Run the local quality pipeline and write JSONL files (nothing is uploaded)")
def export_dataset(svc: Services = Depends(services)):
    return svc.adaptation.export()


@router.post("/adaptation/datasets/upload", response_model=AdaptationJobOut, tags=["adaptation"],
             summary="Upload the TRAIN split to Adaption Labs (requires key + consent + confirmation)")
async def upload_dataset(req: AdaptationUploadRequest, user_id: str = "local", svc: Services = Depends(services)):
    return await svc.adaptation.upload(req.model_dump(), user_id)


@router.post("/adaptation/jobs/{job_id}/refresh", response_model=AdaptationJobOut, tags=["adaptation"])
async def refresh_job(job_id: str, svc: Services = Depends(services)):
    return await svc.adaptation.refresh(job_id)


@router.post("/adaptation/evaluate", tags=["adaptation"],
             summary="Compare base vs adapted local LLMs on the held-out set (both served by Ollama)")
async def evaluate_language(req: LanguageEvalRequest, svc: Services = Depends(services)):
    return await svc.adaptation.evaluate_local(req.base_model, req.adapted_model, req.target_language,
                                               req.max_examples)
