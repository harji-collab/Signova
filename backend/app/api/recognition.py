from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query

from ml.models.registry import DEPLOYABLE_KINDS, RegistryError
from ml.preprocessing.landmarks import LandmarkSequence

from ..core.errors import AppError, NotFoundError
from ..schemas.recognition import DeployRequest, ModelsResponse, ModelVersionOut, PredictionOut, PredictRequest
from ..schemas.training import EvaluationMetricsResponse
from ..services.container import Services
from ..services.recognition.engine import predict_once
from .deps import services

router = APIRouter(prefix="/api", tags=["recognition"])


def model_out(m: dict) -> ModelVersionOut:
    return ModelVersionOut(**{k: m.get(k) for k in ModelVersionOut.model_fields if k in m})


@router.post("/recognition/predict", response_model=PredictionOut,
             summary="Classify one already-segmented landmark sequence (stateless)")
def predict(req: PredictRequest, svc: Services = Depends(services)):
    seq = LandmarkSequence.from_dicts([f.model_dump() for f in req.frames])
    user = svc.users.get_or_create(req.user_id or "local")
    d = predict_once(seq, req.kind, svc.models.get("static"), svc.models.get("dynamic"), svc.engine_config,
                     svc.vocabulary.is_usable, user.dominant_hand, user.threshold_offset,
                     req.camera_aspect or svc.settings.camera_aspect)
    return d.to_dict()


@router.get("/models", response_model=ModelsResponse, tags=["models"])
def list_models(svc: Services = Depends(services)):
    def ks(kind):
        s = svc.models.kind_state(kind)
        s["deployed"] = model_out(s["deployed"]) if s["deployed"] else None
        return s

    return {"static": ks("static"), "dynamic": ks("dynamic"),
            "versions": [model_out(m) for m in svc.registry.list() if m["kind"] in DEPLOYABLE_KINDS]}


@router.get("/models/{model_id}", response_model=ModelVersionOut, tags=["models"])
def get_model(model_id: str, svc: Services = Depends(services)):
    try:
        m = svc.registry.get(model_id)
    except RegistryError as exc:
        raise NotFoundError(str(exc)) from exc
    if m["kind"] not in DEPLOYABLE_KINDS:
        raise NotFoundError(f"{model_id} is a comparison-only {m['kind']} model (see ml.evaluation.evaluate --list)")
    return model_out(m)


@router.post("/models/{model_id}/deploy", response_model=ModelVersionOut, tags=["models"],
             summary="Explicitly deploy a trained candidate (replaces current model of the same kind)")
def deploy_model(model_id: str, req: DeployRequest, svc: Services = Depends(services)):
    if not req.confirm:
        raise AppError("deployment requires confirm=true", code="CONFIRMATION_REQUIRED")
    try:
        return model_out(svc.models.deploy(model_id, req.notes))
    except RegistryError as exc:
        raise AppError(str(exc), code="DEPLOY_FAILED") from exc


@router.post("/models/rollback/{kind}", response_model=ModelVersionOut, tags=["models"],
             summary="Re-deploy the previously deployed model of this kind")
def rollback_model(kind: Literal["static", "dynamic"], svc: Services = Depends(services)):
    try:
        return model_out(svc.models.rollback(kind))
    except RegistryError as exc:
        raise AppError(str(exc), code="ROLLBACK_FAILED") from exc


@router.get("/evaluation/metrics", response_model=EvaluationMetricsResponse, tags=["training"],
            summary="Full evaluation report of a trained model (defaults to the deployed model of `kind`)")
def evaluation_metrics(
    model_id: Optional[str] = Query(default=None),
    kind: Literal["static", "dynamic"] = Query(default="static"),
    svc: Services = Depends(services),
):
    if model_id is None:
        dep = svc.registry.deployed(kind)
        if dep is None:
            raise NotFoundError(f"no deployed {kind} model and no model_id given; the system is untrained",
                                code="MODEL_UNTRAINED", details={"setup_steps": svc.models.kind_state(kind)["setup_steps"]})
        model_id = dep["id"]
    ev = svc.registry.evaluation(model_id)
    if ev is not None and ev.get("kind") not in DEPLOYABLE_KINDS:
        raise NotFoundError(f"{model_id} is a comparison-only model; read its report with ml.evaluation.evaluate")
    if ev is None:
        raise NotFoundError(f"no evaluation report for model {model_id}")
    return ev
