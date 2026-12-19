"""Isolated provider adapter for Adaption Labs (https://docs.adaptionlabs.ai).

Verified against the official Python SDK `adaption==0.21.0` (PyPI, Apache-2.0) by inspecting
the installed package's method signatures and response types:

  client = Adaption(api_key=..., base_url=...)      # auth: Authorization: Bearer <key>
  client.datasets.upload_file(path, name=, processing_mode=, column_mapping=)
        -> UploadCompleteByIDResponse(dataset_id, status)
  client.datasets.adapt(dataset_id, column_mapping=, recipe_specification=, training_type=, estimate=)
        -> DatasetAdaptResponse(run_id, dataset_id, estimated_minutes, estimated_credits_consumed, estimate, ...)
  client.datasets.get_status(dataset_id)
        -> DatasetGetStatusResponse(dataset_id, status: pending|running|awaiting_input|succeeded|failed,
                                    row_count, progress, error_data)
  client.datasets.get_evaluation(dataset_id)
        -> DatasetGetEvaluationResponse(dataset_id, status, quality{grade_before, grade_after, score_before,
                                        score_after, percentile_after, improvement_percent}, raw_results)
  client.datasets.download(dataset_id, file_format="jsonl")
  client.autoscientist.create(dataset_id=, training_method="instruction", ...)  (LLM fine-tuning, credits)
  client.autoscientist.get(experiment_id)

Scope (per the official docs): text / tabular LLM data only. There is NO documented support
for MediaPipe landmark or numeric-feature classifiers, so local gesture model training stays
fully independent of this provider.

This module never fabricates provider responses. When the SDK is missing or no API key is
configured, every operation raises AdaptionNotConfigured.
"""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

SDK_PACKAGE = "adaption"
VERIFIED_SDK_VERSION = "0.21.0"
DOCS_URL = "https://docs.adaptionlabs.ai"

CAPABILITIES = [
    {"name": "dataset_upload", "supported": True, "sdk_method": "datasets.upload_file",
     "notes": "Upload gloss->text JSONL (prompt/completion columns)."},
    {"name": "dataset_optimization", "supported": True, "sdk_method": "datasets.adapt",
     "notes": "Recipes used: deduplication, optional prompt_rephrase. Supports estimate-only (no credits)."},
    {"name": "dataset_status", "supported": True, "sdk_method": "datasets.get_status", "notes": ""},
    {"name": "dataset_quality_evaluation", "supported": True, "sdk_method": "datasets.get_evaluation",
     "notes": "Provider-side quality grades/scores before vs after adaptation."},
    {"name": "dataset_download", "supported": True, "sdk_method": "datasets.download",
     "notes": "Downloads the adapted dataset as JSONL into integrations/adaption/exports/."},
    {"name": "synthetic_examples", "supported": True, "sdk_method": "datasets.invent",
     "notes": "Documented but NOT wired by default: synthetic gloss->text pairs would need human "
              "validation against the vocabulary before use."},
    {"name": "llm_fine_tuning", "supported": True, "sdk_method": "autoscientist.create",
     "notes": "Fine-tunes a hosted LLM (consumes credits). Running the result locally in Ollama requires "
              "exporting/converting weights; not automated here."},
    {"name": "landmark_gesture_classifier_training", "supported": False, "sdk_method": None,
     "notes": "Not documented by Adaption Labs. Gesture models are trained locally (ml/training)."},
]


class AdaptionNotConfigured(RuntimeError):
    pass


class AdaptionProviderError(RuntimeError):
    pass


def sdk_version() -> str | None:
    try:
        return importlib.metadata.version(SDK_PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        return None


def _dump(obj: Any) -> dict:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return obj
    return {"value": str(obj)}


class AdaptionProvider:
    def __init__(self, enabled: bool, api_key: str, base_url: str = "", timeout_s: float = 60.0):
        self.enabled = enabled
        self._api_key = api_key
        self.base_url = base_url
        self.timeout_s = timeout_s
        self._client = None

    # ---- state ----------------------------------------------------------------------------------
    def state(self) -> tuple[str, str]:
        if not self.enabled:
            return "disabled", "Adaption Labs integration is disabled (SIGNOVA_ADAPTION_ENABLED=false)."
        if sdk_version() is None:
            return "sdk_missing", "The official SDK is not installed: pip install -r requirements-adaption.txt"
        if not self._api_key:
            return "not_configured", "No API key configured (SIGNOVA_ADAPTION_API_KEY)."
        return "ready", "Configured. Remote calls are only made on explicit user request."

    @staticmethod
    def setup_steps() -> list[str]:
        return [
            f"Read the official docs: {DOCS_URL}",
            "Create an account / sign in at https://adaptionlabs.ai/app/auth and create an API key under "
            "Settings -> API keys (shown once).",
            "pip install -r requirements-adaption.txt   (installs the official `adaption` SDK)",
            "In .env set SIGNOVA_ADAPTION_ENABLED=true and SIGNOVA_ADAPTION_API_KEY=<your key>; restart the backend.",
            "Grant consent_external_upload in your profile (PUT /api/users/local) before uploading any data.",
            "Curate language examples (POST /api/adaptation/examples) and export them locally first "
            "(POST /api/adaptation/datasets/export) to review exactly what would be uploaded.",
        ]

    def _require(self):
        st, msg = self.state()
        if st != "ready":
            raise AdaptionNotConfigured(msg)
        if self._client is None:
            from adaption import Adaption  # official SDK

            kwargs: dict[str, Any] = {"api_key": self._api_key, "timeout": self.timeout_s}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = Adaption(**kwargs)
        return self._client

    def _call(self, fn, *args, **kwargs) -> Any:
        try:
            return fn(*args, **kwargs)
        except AdaptionNotConfigured:
            raise
        except Exception as exc:  # SDK raises APIStatusError / APIConnectionError / RateLimitError ...
            status = getattr(exc, "status_code", None)
            raise AdaptionProviderError(f"{type(exc).__name__}{f' (HTTP {status})' if status else ''}: {exc}") from exc

    # ---- operations (all synchronous; call from a worker thread) --------------------------------
    def upload_dataset(self, path: Path, name: str) -> dict:
        c = self._require()
        resp = self._call(c.datasets.upload_file, str(path), name=name)
        return _dump(resp)

    def adapt(self, dataset_id: str, estimate_only: bool, deduplication: bool = True,
              prompt_rephrase: bool = False) -> dict:
        c = self._require()
        resp = self._call(
            c.datasets.adapt, dataset_id,
            column_mapping={"prompt": "prompt", "completion": "completion"},
            recipe_specification={"recipes": {"deduplication": deduplication, "prompt_rephrase": prompt_rephrase,
                                              "reasoning_traces": False}},
            training_type="instruction_dataset",
            estimate=estimate_only,
        )
        return _dump(resp)

    def get_status(self, dataset_id: str) -> dict:
        c = self._require()
        return _dump(self._call(c.datasets.get_status, dataset_id))

    def get_evaluation(self, dataset_id: str) -> dict:
        c = self._require()
        return _dump(self._call(c.datasets.get_evaluation, dataset_id))

    def download(self, dataset_id: str, dest: Path) -> Path:
        c = self._require()
        resp = self._call(c.datasets.download, dataset_id, file_format="jsonl")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(resp, "write_to_file"):
            resp.write_to_file(str(dest))
        else:
            dest.write_bytes(resp.read() if hasattr(resp, "read") else bytes(resp))
        return dest

    def start_finetune(self, dataset_id: str, model: str | None = None) -> dict:
        c = self._require()
        kwargs: dict[str, Any] = {"dataset_id": dataset_id, "training_method": "instruction",
                                  "column_mapping": {"prompt": "prompt", "completion": "completion"}}
        if model:
            kwargs["model"] = model
        return _dump(self._call(c.autoscientist.create, **kwargs))

    def get_finetune(self, experiment_id: str) -> dict:
        c = self._require()
        return _dump(self._call(c.autoscientist.get, experiment_id))
