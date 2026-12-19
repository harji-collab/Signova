from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ComponentState = Literal["ready", "degraded", "unavailable", "disabled", "untrained", "not_configured", "error"]
LanguageCode = Literal["en", "ta"]


class APIModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class ErrorDetail(APIModel):
    code: str
    message: str
    details: Any = None


class ErrorResponse(APIModel):
    error: ErrorDetail


class OkResponse(APIModel):
    ok: bool = True
    message: str = ""


class ComponentStatus(APIModel):
    name: str
    state: ComponentState
    detail: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)
    setup_steps: list[str] = Field(default_factory=list)


class HealthResponse(APIModel):
    status: Literal["ok"] = "ok"
    app: str = "SIGNOVA"
    version: str
    time: str


class HardwareInfo(APIModel):
    platform: str
    python: str
    torch_installed: bool
    torch_version: Optional[str] = None
    cuda_available: bool
    cuda_device: Optional[str] = None
    onnxruntime_providers: list[str]


class SystemStatusResponse(APIModel):
    app: str = "SIGNOVA"
    version: str
    env: str
    hardware: HardwareInfo
    components: dict[str, ComponentStatus]
    limitations: list[str]


class LandmarkFrameIn(APIModel):
    """One frame of MediaPipe landmarks (normalized image coordinates). Never image pixels.

    left_hand / right_hand are the SIGNER'S anatomical hands. Missing parts are null.
    """

    t: float = Field(description="client timestamp in milliseconds")
    left_hand: Optional[list[list[float]]] = Field(default=None, description="21 x [x,y,z]")
    right_hand: Optional[list[list[float]]] = Field(default=None, description="21 x [x,y,z]")
    pose: Optional[list[list[float]]] = Field(default=None, description="33 x [x,y,z,visibility]")
    face: Optional[list[list[float]]] = Field(
        default=None, description="478/468-point face mesh or the 17-point FACE_SUBSET, each [x,y,z]"
    )
