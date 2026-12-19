"""Backend orchestration of language-model adaptation (Module 5)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from integrations.adaption.dataset import Example, quality_pipeline, write_jsonl
from integrations.adaption.evaluation import evaluate_model
from integrations.adaption.provider import (
    CAPABILITIES,
    AdaptionNotConfigured,
    AdaptionProvider,
    AdaptionProviderError,
    sdk_version,
)
from integrations.ollama.client import OllamaError
from ml.vocabulary import Vocabulary

from ..core.errors import AppError, NotFoundError, ServiceUnavailableError
from ..db.database import Database
from ..db.models import AdaptationJob, UserProfile
from .feedback import FeedbackService
from .language import LanguageService


def job_out(j: AdaptationJob) -> dict:
    return {"id": j.id, "provider": j.provider, "operation": j.operation, "remote_id": j.remote_id,
            "status": j.status, "request": j.request, "response": j.response, "error": j.error,
            "created_at": j.created_at.isoformat(), "updated_at": j.updated_at.isoformat()}


class AdaptationService:
    def __init__(self, db: Database, provider: AdaptionProvider, feedback: FeedbackService,
                 vocabulary: Vocabulary, language: LanguageService, export_dir: Path):
        self.db = db
        self.provider = provider
        self.feedback = feedback
        self.vocabulary = vocabulary
        self.language = language
        self.export_dir = Path(export_dir)

    def status(self) -> dict:
        state, msg = self.provider.state()
        with self.db.session() as s:
            jobs = [job_out(j) for j in s.scalars(select(AdaptationJob).order_by(AdaptationJob.created_at.desc()).limit(20))]
        return {
            "provider": "adaption_labs", "state": state, "message": msg,
            "sdk_installed": sdk_version() is not None, "sdk_version": sdk_version(),
            "setup_steps": [] if state == "ready" else self.provider.setup_steps(),
            "capabilities": CAPABILITIES, "examples": self.feedback.example_counts(), "jobs": jobs,
        }

    # ---- local data pipeline -----------------------------------------------------------------
    def _pipeline(self) -> dict:
        exs = [Example(e.gloss_sequence, e.target_language, e.text, e.split, e.origin, e.consent)
               for e in self.feedback.list_examples()]
        known = {e.gloss for e in self.vocabulary.entries()}
        return quality_pipeline(exs, known)

    def export(self) -> dict:
        res = self._pipeline()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        train_p = self.export_dir / f"gloss2text-train-{stamp}.jsonl"
        held_p = self.export_dir / f"gloss2text-heldout-{stamp}.jsonl"
        n_train = write_jsonl(res["train"], train_p)
        n_held = write_jsonl(res["heldout"], held_p)
        return {"train_file": str(train_p), "heldout_file": str(held_p), "train": n_train, "heldout": n_held,
                "rejected": res["rejected"],
                "note": "Only the train file is ever uploaded. The held-out file stays local for evaluation."}

    # ---- remote operations (explicit, consented) -----------------------------------------------
    async def upload(self, req: dict, user_id: str = "local") -> dict:
        if not req.get("confirm_external_upload"):
            raise AppError("confirm_external_upload must be true: this sends data off this machine",
                           code="CONSENT_REQUIRED", status_code=403)
        with self.db.session() as s:
            u = s.get(UserProfile, user_id)
            if u is None or not u.consent_external_upload:
                raise AppError("user profile has not granted consent_external_upload", code="CONSENT_REQUIRED",
                               status_code=403)
        state, msg = self.provider.state()
        if state != "ready":
            raise ServiceUnavailableError(msg, code="ADAPTION_NOT_CONFIGURED",
                                          details={"setup_steps": self.provider.setup_steps()})
        exported = self.export()
        if exported["train"] == 0:
            raise AppError("no valid training examples to upload", code="NO_EXAMPLES")
        with self.db.session() as s:
            job = AdaptationJob(operation="upload", status="uploading",
                                request={"file": exported["train_file"], "rows": exported["train"], **req})
            s.add(job)
            s.flush()
            job_id = job.id
        try:
            resp = await asyncio.to_thread(self.provider.upload_dataset, Path(exported["train_file"]),
                                           f"signova-gloss2text-{job_id[:8]}")
            dataset_id = resp.get("dataset_id")
            adapt_resp = None
            if req.get("run_adapt") and dataset_id:
                adapt_resp = await asyncio.to_thread(
                    self.provider.adapt, dataset_id, bool(req.get("estimate_only", True)),
                    bool(req.get("deduplication", True)), bool(req.get("prompt_rephrase", False)))
            self._update(job_id, remote_id=dataset_id, status=resp.get("status", "uploaded"),
                         response={"upload": resp, "adapt": adapt_resp})
        except (AdaptionProviderError, AdaptionNotConfigured) as exc:
            self._update(job_id, status="error", error=str(exc))
            raise ServiceUnavailableError(str(exc), code="ADAPTION_ERROR") from exc
        return self.get_job(job_id)

    async def refresh(self, job_id: str) -> dict:
        job = self.get_job(job_id)
        if not job["remote_id"]:
            raise AppError("job has no remote dataset id", code="NO_REMOTE_ID")
        try:
            st = await asyncio.to_thread(self.provider.get_status, job["remote_id"])
            resp = dict(job["response"] or {})
            resp["status"] = st
            if st.get("status") == "succeeded":
                resp["evaluation"] = await asyncio.to_thread(self.provider.get_evaluation, job["remote_id"])
            self._update(job_id, status=st.get("status", "unknown"), response=resp)
        except (AdaptionProviderError, AdaptionNotConfigured) as exc:
            self._update(job_id, error=str(exc))
            raise ServiceUnavailableError(str(exc), code="ADAPTION_ERROR") from exc
        return self.get_job(job_id)

    def _update(self, job_id: str, **fields) -> None:
        with self.db.session() as s:
            j = s.get(AdaptationJob, job_id)
            for k, v in fields.items():
                setattr(j, k, v)

    def get_job(self, job_id: str) -> dict:
        with self.db.session() as s:
            j = s.get(AdaptationJob, job_id)
            if j is None:
                raise NotFoundError(f"adaptation job {job_id} not found")
            return job_out(j)

    # ---- local base vs adapted comparison --------------------------------------------------------
    async def evaluate_local(self, base_model: str, adapted_model: str | None, language: str,
                             max_examples: int) -> dict:
        held = [e for e in self._pipeline()["heldout"] if e.target_language == language][:max_examples]
        if not held:
            raise AppError("no held-out examples for this language; add examples with split='heldout'",
                           code="NO_HELDOUT")
        examples = [{"glosses": e.glosses, "target_language": e.target_language, "text": e.text} for e in held]

        def make_gen(model: str):
            async def gen(glosses: list[str], lang: str) -> dict:
                out, problems = await self.language.llm_render(glosses, lang, model=model)
                bad, total = self.language.unexplained_words(out) if lang == "en" else (None, None)
                return {"text": out.sentence, "method": "rule_based" if problems else "llm",
                        "unsupported_words": bad, "total_words": total}
            return gen

        results: dict[str, Any] = {"language": language, "heldout_examples": len(examples)}
        for label, model in (("base", base_model), ("adapted", adapted_model)):
            if not model:
                continue
            try:
                results[label] = {"model": model, **(await evaluate_model(examples, make_gen(model)))}
            except OllamaError as exc:
                results[label] = {"model": model, "error": str(exc)}
        return results
