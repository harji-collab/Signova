"""Environment-based settings. Every value can be overridden with a SIGNOVA_* environment
variable or in the repository-root .env file (see .env.example)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SIGNOVA_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- server ----
    env: Literal["development", "production", "test"] = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    log_level: str = "INFO"

    # ---- paths ----
    data_dir: Path = REPO_ROOT / "data"
    database_url: str = ""  # default: sqlite:///<data_dir>/signova.db
    dataset_dir: Path = REPO_ROOT / "ml" / "datasets" / "local"
    vocabulary_path: Path = REPO_ROOT / "ml" / "datasets" / "vocabulary.json"
    models_dir: Path = REPO_ROOT / "ml" / "models"
    assets_dir: Path = REPO_ROOT / "assets" / "signs"

    # ---- vocabulary ----
    strict_vocabulary: bool = True  # only validated signs may be recorded/recognized/rendered

    # ---- recognition ----
    recognition_max_sessions: int = 1
    frame_queue_size: int = 8                # bounded per-session frame queue (drop-oldest)
    max_frame_bytes: int = 64_000            # reject oversized WS messages
    inference_interval_ms: int = 100         # min time between classifier calls per session
    status_interval_ms: int = 250            # min time between tracking status messages
    speech_repeat_ms: int = 3000             # Sign to Voice auto-speech: same words not repeated within this
    accept_threshold: float = 0.85           # calibrated prob to auto-accept a token
    uncertain_threshold: float = 0.55        # below this -> unknown gesture (rejected)
    min_margin: float = 0.20                 # top1 - top2 margin needed to auto-accept
    require_confirmation: bool = False       # if true every prediction needs user confirmation
    duplicate_window_ms: int = 1500          # same sign not re-emitted within this window w/o reset
    still_speed: float = 0.35                # shoulder-widths/s below which hands are "holding"
    moving_speed: float = 0.8                # shoulder-widths/s above which hands are "moving"
    static_hold_frames: int = 8
    static_hold_ms: int = 0                  # also require the hold to last this long (0 = frames only)
    min_agreement: float = 0.6               # share of hold sub-windows that must agree with the result
    camera_aspect: float = 4 / 3             # default camera width/height if the client does not send it
    dynamic_min_frames: int = 10
    dynamic_max_frames: int = 90
    end_hold_frames: int = 4
    no_hand_frames: int = 4

    # ---- LLM (Ollama) ----
    llm_enabled: bool = True
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_s: float = 30.0
    ollama_availability_ttl_s: float = 15.0

    # ---- speech ----
    whisper_model: str = "small"             # tiny | base | small | medium | large-v3 | path
    whisper_device: Literal["cpu", "cuda", "auto"] = "cpu"
    whisper_compute_type: str = "int8"       # int8 on CPU; float16 on CUDA
    whisper_beam_size: int = 1
    whisper_vad: bool = True
    whisper_cache_dir: Path | None = None   # default: <data_dir>/whisper
    speech_languages: list[str] = Field(default_factory=lambda: ["en", "ta"])
    max_audio_bytes: int = 10_000_000
    max_audio_seconds: float = 60.0
    tts_backend: Literal["disabled", "sapi"] = "disabled"  # optional local TTS (Windows SAPI)

    # ---- training ----
    training_python: str = ""                # interpreter for training subprocess (default: current)

    # ---- Adaption Labs (optional, disabled unless key provided) ----
    adaption_enabled: bool = False
    adaption_api_key: str = ""
    adaption_base_url: str = ""              # empty -> SDK default
    adaption_timeout_s: float = 60.0

    @field_validator("cors_origins", "speech_languages", mode="before")
    @classmethod
    def _split_csv(cls, v):
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("["):
                import json

                return json.loads(s)
            return [x.strip() for x in s.split(",") if x.strip()]
        return v

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'signova.db').as_posix()}"

    @property
    def runs_dir(self) -> Path:
        return self.models_dir / "runs"

    @property
    def registry_path(self) -> Path:
        return self.models_dir / "registry.json"

    @property
    def adaption_configured(self) -> bool:
        return self.adaption_enabled and bool(self.adaption_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
