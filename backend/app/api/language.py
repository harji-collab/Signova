from __future__ import annotations

import asyncio
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import Response

from ml.vocabulary import SPACE_TOKEN

from ..core.errors import AppError
from ..schemas.common import OkResponse
from ..schemas.misc import (
    AssetValidationRequest,
    SignAssetListResponse,
    SignAssetOut,
    SynthesizeRequest,
    TranscriptionResponse,
)
from ..schemas.translation import GlossToTextRequest, GlossToTextResponse, TextToGlossRequest, TextToGlossResponse
from ..services.assets import asset_out
from ..services.container import Services
from .deps import services

router = APIRouter(prefix="/api")


# ---- translation ----------------------------------------------------------------------------
@router.post("/translation/gloss-to-text", response_model=GlossToTextResponse, tags=["translation"],
             summary="Confirmed sign glosses -> sentence (LLM suggestion validated, literal fallback)")
async def gloss_to_text(req: GlossToTextRequest, svc: Services = Depends(services)):
    # _SPACE (word break between fingerspelled letters) is a reserved buffer token, not a sign
    unknown = [g for g in req.glosses if g != SPACE_TOKEN and svc.vocabulary.get(g) is None]
    if unknown:
        raise AppError(f"unknown glosses: {unknown}", code="UNKNOWN_GLOSS", status_code=422)
    return await svc.language.gloss_to_text(req.glosses, req.target_language, req.use_llm)


@router.post("/translation/text-to-gloss", response_model=TextToGlossResponse, tags=["translation"],
             summary="Text -> constrained gloss sequence + sign playback plan")
async def text_to_gloss(req: TextToGlossRequest, svc: Services = Depends(services)):
    text = req.text.strip()
    if not text:
        raise AppError("text is empty", code="VALIDATION_ERROR", status_code=422)
    return await svc.language.text_to_gloss(text, req.source_language, req.use_llm)


# ---- speech -----------------------------------------------------------------------------------
@router.post("/speech/transcribe", response_model=TranscriptionResponse, tags=["speech"],
             summary="Transcribe an audio clip with local Faster-Whisper (audio is not stored)")
async def transcribe(
    file: UploadFile = File(..., description="audio: webm/ogg/wav/mp3/m4a, <= 60 s"),
    language: Literal["en", "ta", "auto"] = Form(default="en"),
    svc: Services = Depends(services),
):
    data = await file.read(svc.settings.max_audio_bytes + 1)
    return await asyncio.to_thread(svc.speech.transcribe, data, None if language == "auto" else language)


@router.post("/speech/synthesize", tags=["speech"], response_class=Response,
             responses={200: {"content": {"audio/wav": {}}}},
             summary="Optional local TTS (disabled by default; the browser SpeechSynthesis API is primary)")
async def synthesize(req: SynthesizeRequest, svc: Services = Depends(services)):
    wav = await asyncio.to_thread(svc.speech.synthesize, req.text, req.language)
    return Response(content=wav, media_type="audio/wav")


# ---- sign assets ---------------------------------------------------------------------------
@router.get("/sign-assets", response_model=SignAssetListResponse, tags=["sign-assets"])
def list_assets(gloss: Optional[str] = None,
                status: Optional[Literal["pending", "validated", "rejected"]] = None,
                svc: Services = Depends(services)):
    items = svc.assets.list(gloss, status)
    return {"assets": [asset_out(a) for a in items], "total": len(items),
            "fingerspelling_available": svc.assets.fingerspelling_available()}


@router.post("/sign-assets", response_model=SignAssetOut, status_code=201, tags=["sign-assets"],
             summary="Upload a licensed / self-recorded sign asset (starts as pending review)")
async def upload_asset(
    file: UploadFile = File(...),
    gloss: str = Form(..., pattern=r"^[A-Z][A-Z0-9_]{0,39}$"),
    source: str = Form(..., min_length=1, max_length=512),
    license: str = Form(..., min_length=1, max_length=256),
    attribution: str = Form(default="", max_length=512),
    duration_ms: Optional[int] = Form(default=None, ge=100, le=60000),
    notes: str = Form(default="", max_length=1000),
    svc: Services = Depends(services),
):
    data = await file.read(50 * 1024 * 1024 + 1)
    a = await asyncio.to_thread(svc.assets.upload, file.filename or "upload", data, gloss, source, license,
                                attribution, duration_ms, notes)
    return asset_out(a)


@router.post("/sign-assets/{asset_id}/validation", response_model=SignAssetOut, tags=["sign-assets"])
def validate_asset(asset_id: str, req: AssetValidationRequest, svc: Services = Depends(services)):
    return asset_out(svc.assets.set_validation(asset_id, req.status, req.validated_by, req.notes))


@router.delete("/sign-assets/{asset_id}", response_model=OkResponse, tags=["sign-assets"])
def delete_asset(asset_id: str, svc: Services = Depends(services)):
    svc.assets.delete(asset_id)
    return {"ok": True, "message": "deleted"}


@router.post("/sign-assets/sync", tags=["sign-assets"], summary="Re-read assets/signs/manifest.json")
def sync_assets(svc: Services = Depends(services)):
    return svc.assets.sync_manifest()
