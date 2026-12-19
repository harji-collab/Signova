from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from ..core.errors import AppError, NotFoundError
from ..schemas.common import HealthResponse, SystemStatusResponse
from ..schemas.misc import (
    AddSignRequest,
    CalibrationRequest,
    DeleteDataRequest,
    PrivacySummaryResponse,
    UserProfileOut,
    UserProfileUpdate,
    ValidateSignRequest,
    VocabularyEntryOut,
    VocabularyResponse,
)
from ..services.container import APP_VERSION, Services
from ..services.users import profile_out
from ml.preprocessing.landmarks import LandmarkSequence
from ml.vocabulary import VocabularyEntry
from .deps import services

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
def health():
    return HealthResponse(version=APP_VERSION, time=datetime.now(timezone.utc).isoformat(timespec="seconds"))


@router.get("/system/status", response_model=SystemStatusResponse, summary="Component readiness + setup steps")
async def system_status(svc: Services = Depends(services)):
    return await svc.system_status()


# ---- vocabulary ------------------------------------------------------------------------------
def _vocab_response(svc: Services) -> dict:
    v = svc.vocabulary
    data = v.data
    counts = svc.datasets.statistics()["labels"]
    assets = svc.assets.counts_by_gloss()
    entries = []
    for e in data.entries:
        d = e.model_dump()
        d["usable"] = v.is_usable(e.gloss)
        d["sample_count"] = counts.get(e.gloss, {}).get("total", 0)
        d["validated_asset_count"] = assets.get(e.gloss, 0)
        entries.append(VocabularyEntryOut(**d))
    return {"name": data.name, "sign_language": data.sign_language, "version": data.version, "notice": data.notice,
            "strict_mode": v.strict, "summary": v.summary(), "entries": entries}


@router.get("/vocabulary", response_model=VocabularyResponse, tags=["vocabulary"])
def get_vocabulary(svc: Services = Depends(services)):
    return _vocab_response(svc)


@router.post("/vocabulary", response_model=VocabularyEntryOut, status_code=201, tags=["vocabulary"],
             summary="Add a candidate sign (starts unvalidated)")
def add_sign(req: AddSignRequest, svc: Services = Depends(services)):
    try:
        e = svc.vocabulary.add_entry(VocabularyEntry(**req.model_dump()))
    except ValueError as exc:
        raise AppError(str(exc), code="CONFLICT", status_code=409) from exc
    return VocabularyEntryOut(**e.model_dump(), usable=svc.vocabulary.is_usable(e.gloss))


@router.post("/vocabulary/{gloss}/validation", response_model=VocabularyEntryOut, tags=["vocabulary"],
             summary="Record human validation of a sign (validated_by + reference required)")
def validate_sign(gloss: str, req: ValidateSignRequest, svc: Services = Depends(services)):
    try:
        e = svc.vocabulary.set_validation(gloss, req.status, req.validated_by, req.reference, req.notes,
                                          req.motion, req.hands, req.uses_face)
    except KeyError as exc:
        raise NotFoundError(f"gloss {gloss} not in vocabulary") from exc
    except ValueError as exc:
        raise AppError(str(exc), code="VALIDATION_ERROR", status_code=422) from exc
    return VocabularyEntryOut(**e.model_dump(), usable=svc.vocabulary.is_usable(e.gloss))


# ---- users / personalization ------------------------------------------------------------------
@router.get("/users/{user_id}", response_model=UserProfileOut, tags=["personalization"])
def get_user(user_id: str, svc: Services = Depends(services)):
    _check_user_id(user_id)
    return profile_out(svc.users.get_or_create(user_id))


@router.put("/users/{user_id}", response_model=UserProfileOut, tags=["personalization"])
def update_user(user_id: str, req: UserProfileUpdate, svc: Services = Depends(services)):
    _check_user_id(user_id)
    changes = req.model_dump(exclude_unset=True)
    for key in ("favorite_glosses", "hidden_glosses"):
        if key in changes and changes[key] is not None:
            unknown = [g for g in changes[key] if svc.vocabulary.get(g) is None]
            if unknown:
                raise AppError(f"unknown glosses: {unknown}", code="UNKNOWN_GLOSS")
    return profile_out(svc.users.update(user_id, changes))


@router.post("/users/{user_id}/calibration", tags=["personalization"],
             summary="Calibrate rest position from 2-5 s of resting-hands landmarks")
def calibrate(user_id: str, req: CalibrationRequest, svc: Services = Depends(services)):
    _check_user_id(user_id)
    seq = LandmarkSequence.from_dicts([f.model_dump() for f in req.frames])
    return {"user_id": user_id, "calibration": svc.users.calibrate(user_id, seq)}


def _check_user_id(user_id: str) -> None:
    import re

    if not re.match(r"^[A-Za-z0-9_.-]{1,64}$", user_id):
        raise AppError("invalid user id", code="VALIDATION_ERROR", status_code=422)


# ---- privacy ----------------------------------------------------------------------------------
@router.get("/privacy/summary", response_model=PrivacySummaryResponse, tags=["privacy"])
def privacy_summary(svc: Services = Depends(services)):
    return svc.privacy_summary()


@router.post("/privacy/delete", tags=["privacy"], summary="Permanently delete local data (confirm='DELETE')")
def privacy_delete(req: DeleteDataRequest, svc: Services = Depends(services)):
    return {"deleted": svc.delete_data(req.scope, req.user_id)}
