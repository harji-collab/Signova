"""Builds and wires every service once at application startup."""
from __future__ import annotations

import importlib.util
import logging
import platform
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select

from integrations.adaption.provider import AdaptionProvider
from integrations.ollama.client import OllamaClient
from ml.datasets.store import DatasetStore
from ml.models.registry import ModelRegistry
from ml.vocabulary import Vocabulary

from ..core.config import REPO_ROOT, Settings
from ..db.database import Database
from ..db.models import AdaptationJob, FeedbackItem, LanguageExample, SignAsset, UserProfile
from .adaptation import AdaptationService
from .assets import AssetService
from .feedback import FeedbackService
from .image_datasets import ImageDatasetService
from .language import LanguageService
from .models import ModelService
from .recognition.engine import EngineConfig
from .recognition.session import SessionManager
from .speech import SpeechService
from .training import TrainingService, readiness
from .users import UserService

log = logging.getLogger("signova")

LIMITATIONS = [
    "SIGNOVA recognizes ONLY the signs in its validated vocabulary that you have recorded and trained. "
    "It does not translate unrestricted Indian Sign Language.",
    "Recognition accuracy depends entirely on your own recorded data; metrics are only meaningful when "
    "evaluated on signers not seen in training (signer_independent=true).",
    "Gloss-to-sentence conversion with the local LLM is a suggestion; the confirmed sign tokens remain the source of truth.",
    "Voice-to-sign plays only validated, licensed sign assets you provide; everything else is shown as labelled text.",
    "ISL grammar (spatial reference, classifiers, non-manual markers) is not modelled beyond the facial landmarks used as features.",
]


@lru_cache(maxsize=1)
def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "python": sys.version.split()[0],
                            "torch_installed": importlib.util.find_spec("torch") is not None,
                            "torch_version": None, "cuda_available": False, "cuda_device": None}
    try:
        import onnxruntime as ort

        info["onnxruntime_providers"] = ort.get_available_providers()
    except ImportError:
        info["onnxruntime_providers"] = []
    if info["torch_installed"]:
        try:
            import torch

            info["torch_version"] = torch.__version__
            info["cuda_available"] = bool(torch.cuda.is_available())
            if info["cuda_available"]:
                info["cuda_device"] = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover
            pass
    return info


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(settings.resolved_database_url)
        self.db.create_all()
        self.vocabulary = Vocabulary(settings.vocabulary_path, strict=settings.strict_vocabulary)
        self.datasets = DatasetStore(settings.dataset_dir)
        self.registry = ModelRegistry(settings.models_dir)
        self.models = ModelService(self.registry)
        self.models.reload()
        self.engine_config = EngineConfig.from_settings(settings)
        self.sessions = SessionManager(settings.recognition_max_sessions)
        self.users = UserService(self.db)
        self.assets = AssetService(self.db, settings.assets_dir, self.vocabulary)
        self.ollama = OllamaClient(settings.ollama_url, settings.ollama_model, settings.ollama_timeout_s,
                                   settings.ollama_availability_ttl_s)
        self.language = LanguageService(self.vocabulary, self.assets, self.ollama, settings.llm_enabled)
        self.speech = SpeechService(
            settings.whisper_model, settings.whisper_device, settings.whisper_compute_type,
            settings.whisper_beam_size, settings.whisper_vad, settings.speech_languages,
            settings.max_audio_bytes, settings.max_audio_seconds, settings.whisper_cache_dir or (settings.data_dir / "whisper"),
            settings.tts_backend,
        )
        self.image_datasets = ImageDatasetService(settings, self.vocabulary)
        self.training = TrainingService(self.db, settings, self.datasets, self.vocabulary, self.registry,
                                        self.image_datasets)
        self.feedback = FeedbackService(self.db, self.datasets, self.vocabulary, settings.data_dir / "feedback")
        self.adaption_provider = AdaptionProvider(settings.adaption_enabled, settings.adaption_api_key,
                                                  settings.adaption_base_url, settings.adaption_timeout_s)
        self.adaptation = AdaptationService(self.db, self.adaption_provider, self.feedback, self.vocabulary,
                                            self.language, settings.data_dir / "adaption_exports")

    def startup(self) -> None:
        self.users.get_or_create("local")
        res = self.assets.sync_manifest()
        if res["synced"] or res["errors"]:
            log.info("Sign asset manifest: %s", res)
        stale = self.training.recover_stale()
        if stale:
            log.warning("Marked %d stale training job(s) as failed", stale)

    def shutdown(self) -> None:
        self.training.shutdown()
        self.image_datasets.shutdown()

    # ---- status ---------------------------------------------------------------------------------
    async def system_status(self) -> dict:
        s = self.settings
        comps: dict[str, dict] = {}
        vs = self.vocabulary.summary()
        comps["vocabulary"] = {
            "name": "Sign vocabulary", "state": "ready" if vs["usable"] else "untrained",
            "detail": f"{vs['validated']} validated / {vs['total']} candidate signs"
                      + ("" if vs["usable"] else " - no sign is usable until validated"),
            "meta": vs,
            "setup_steps": [] if vs["usable"] else [
                "Verify each sign with a qualified ISL signer or the ISLRTC ISL dictionary, then "
                "POST /api/vocabulary/{gloss}/validation with validated_by and reference."],
        }
        for kind in ("static", "dynamic"):
            ks = self.models.kind_state(kind)
            comps[f"{kind}_model"] = {
                "name": f"{kind.capitalize()} gesture classifier",
                "state": {"deployed": "ready", "untrained": "untrained", "load_error": "error"}[ks["state"]],
                "detail": ks["detail"] or f"model {ks['deployed']['id']}",
                "meta": {"model_id": ks["deployed"]["id"] if ks["deployed"] else None},
                "setup_steps": ks["setup_steps"],
            }
        stats = self.datasets.statistics()
        comps["dataset"] = {
            "name": "Landmark dataset", "state": "ready" if stats["total_samples"] else "untrained",
            "detail": f"{stats['total_samples']} samples from {len(stats['signers'])} signer(s)",
            "meta": {"total_samples": stats["total_samples"], "versions": stats["versions"]},
        }
        if not s.llm_enabled:
            comps["llm"] = {"name": "Ollama LLM", "state": "disabled", "detail": "disabled by configuration"}
        else:
            st = await self.ollama.status()
            ok = st["reachable"] and st["model_available"]
            comps["llm"] = {
                "name": "Ollama LLM", "state": "ready" if ok else ("degraded" if st["reachable"] else "unavailable"),
                "detail": st["error"] or f"{s.ollama_model} ready",
                "meta": {"url": s.ollama_url, "model": s.ollama_model, "models": st["models"]},
                "setup_steps": [] if ok else [
                    "Install Ollama: https://ollama.com/download (Windows installer) or: winget install Ollama.Ollama",
                    f"ollama pull {s.ollama_model}",
                    "Ollama runs on http://127.0.0.1:11434 by default. Core recognition works without it."],
            }
        sp = self.speech.status()
        comps["speech"] = {
            "name": "Speech recognition (Faster-Whisper)",
            "state": "ready" if sp["loaded"] else ("error" if sp["load_error"] else ("ready" if sp["installed"] else "unavailable")),
            "detail": (f"model '{sp['model']}' loaded on {sp['device']}" if sp["loaded"] else
                       sp["load_error"] or f"model '{sp['model']}' loads on first use (downloads once from Hugging Face)"),
            "meta": sp,
        }
        n_valid = len(self.assets.list(status="validated"))
        comps["sign_assets"] = {
            "name": "Sign asset library", "state": "ready" if n_valid else "untrained",
            "detail": f"{n_valid} validated asset(s); fingerspelling "
                      f"{'available' if self.assets.fingerspelling_available() else 'not available'}",
            "setup_steps": [] if n_valid else [
                "Add licensed or self-recorded sign videos to assets/signs and list them in assets/signs/manifest.json, "
                "or upload via POST /api/sign-assets; then validate each one."],
        }
        ad = self.adaptation.status()
        comps["adaptation"] = {"name": "Adaption Labs integration",
                               "state": {"ready": "ready", "disabled": "disabled"}.get(ad["state"], "not_configured"),
                               "detail": ad["message"], "setup_steps": ad["setup_steps"]}
        comps["recognition_sessions"] = {"name": "Recognition sessions", "state": "ready",
                                         "detail": f"{self.sessions.active_count}/{self.sessions.max_sessions} active"}
        return {"version": APP_VERSION, "env": s.env, "hardware": hardware_info(),
                "components": {k: {"name": v["name"], "state": v["state"], "detail": v.get("detail", ""),
                                   "meta": v.get("meta", {}), "setup_steps": v.get("setup_steps", [])}
                               for k, v in comps.items()},
                "limitations": LIMITATIONS}

    def dataset_statistics(self, min_per_class: int = 10) -> dict:
        stats = self.datasets.statistics()
        warnings = []
        if stats["total_samples"] and len(stats["signers"]) < 3:
            warnings.append(f"only {len(stats['signers'])} signer(s): evaluation will NOT be signer-independent "
                            "(record at least 3 different people for honest metrics)")
        if stats["imbalance_ratio"] and stats["imbalance_ratio"] > 3:
            warnings.append(f"class imbalance ratio {stats['imbalance_ratio']} (max/min samples per sign); "
                            "class weights are applied, but recording more samples for small classes is better")
        stats["readiness"] = {k: readiness(stats, self.vocabulary, k, min_per_class) for k in ("static", "dynamic")}
        stats["warnings"] = warnings
        stats["min_samples_per_class"] = min_per_class
        return stats

    # ---- privacy -------------------------------------------------------------------------------
    def privacy_summary(self) -> dict:
        with self.db.session() as s:
            counts = {
                "landmark_samples": len(self.datasets.list_samples()),
                "image_datasets": len(self.image_datasets.list()),
                "feedback_items": int(s.scalar(select(func.count()).select_from(FeedbackItem)) or 0),
                "language_examples": int(s.scalar(select(func.count()).select_from(LanguageExample)) or 0),
                "user_profiles": int(s.scalar(select(func.count()).select_from(UserProfile)) or 0),
                "adaptation_jobs": int(s.scalar(select(func.count()).select_from(AdaptationJob)) or 0),
                "sign_assets": int(s.scalar(select(func.count()).select_from(SignAsset)) or 0),
            }
        return {
            "stores_camera_frames": False,
            "stores_audio": False,
            "data_locations": {
                "landmark_dataset": str(self.settings.dataset_dir),
                "image_dataset_landmarks": str(self.image_datasets.root) + " (landmarks + reports only; "
                                                                           "source images are never copied)",
                "database": self.settings.resolved_database_url,
                "feedback_landmarks": str(self.settings.data_dir / "feedback"),
                "models": str(self.settings.models_dir / "runs"),
                "adaptation_exports": str(self.settings.data_dir / "adaption_exports"),
                "speech_model_cache": str(self.settings.whisper_cache_dir or (self.settings.data_dir / "whisper")),
            },
            "counts": counts,
            "external_services": {
                "ollama": f"local only ({self.settings.ollama_url})",
                "faster_whisper": "local inference; model weights downloaded once from Hugging Face",
                "adaption_labs": "never contacted unless enabled, configured, consented and explicitly requested",
                "mediapipe": "runs in the browser; model files fetched once (or served locally after "
                             "scripts/download_assets.py)",
            },
        }

    def delete_data(self, scope: str, user_id: str | None) -> dict:
        deleted: dict[str, int] = {}
        if scope in ("all", "samples"):
            deleted["landmark_samples"] = self.datasets.delete_all(signer_id=user_id)
            if user_id is None:
                deleted["image_datasets"] = self.image_datasets.delete_all()
            if scope == "all" and user_id is None and self.datasets.versions_dir.exists():
                n = 0
                for p in self.datasets.versions_dir.glob("v*.json"):
                    p.unlink()
                    n += 1
                deleted["dataset_versions"] = n
        with self.db.session() as s:
            if scope in ("all", "feedback"):
                q = select(FeedbackItem)
                if user_id:
                    q = q.where(FeedbackItem.user_id == user_id)
                items = list(s.scalars(q))
                for f in items:
                    if f.landmarks_path and Path(f.landmarks_path).exists():
                        Path(f.landmarks_path).unlink()
                    s.delete(f)
                deleted["feedback_items"] = len(items)
            if scope in ("all", "language_examples"):
                q = delete(LanguageExample)
                if user_id:
                    q = q.where(LanguageExample.user_id == user_id)
                deleted["language_examples"] = s.execute(q).rowcount or 0
            if scope in ("all", "adaptation_jobs"):
                deleted["adaptation_jobs"] = s.execute(delete(AdaptationJob)).rowcount or 0
            if scope in ("all", "profiles"):
                q = delete(UserProfile)
                if user_id:
                    q = q.where(UserProfile.id == user_id)
                deleted["user_profiles"] = s.execute(q).rowcount or 0
        if scope in ("all", "models") and user_id is None:
            n = 0
            if self.registry.runs_dir.exists():
                n = sum(1 for p in self.registry.runs_dir.iterdir() if p.is_dir())
                shutil.rmtree(self.registry.runs_dir)
            if self.registry.path.exists():
                self.registry.path.unlink()
            deleted["trained_models"] = n
            self.models.reload()
        if scope == "all" and user_id is None:
            exports = self.settings.data_dir / "adaption_exports"
            if exports.exists():
                shutil.rmtree(exports)
                deleted["adaptation_exports_dir"] = 1
        self.users.get_or_create("local")
        return deleted


APP_VERSION = "0.1.0"
