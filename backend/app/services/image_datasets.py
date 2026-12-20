"""Bulk image-dataset imports for the Training Studio.

The heavy work (decoding every image, MediaPipe landmark extraction, splitting) runs in a
separate Python process (`python -m ml.datasets.isl_images.importer --work <dir>`), like
training, so the API stays responsive. Class discovery and the Sign Dictionary mapping run
synchronously in the API process first, so the request is answered immediately with the
per-folder mapping, and vocabulary writes never race between processes.

Only derived data is stored (landmarks, hashes, 16x16 thumbnails for leakage checks, reports)
under <data_dir>/image_datasets/<id>/; source images are read in place and never copied,
modified or deleted.
"""
from __future__ import annotations

import csv
import json
import logging
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.datasets.isl_images import importer
from ml.datasets.isl_images.labels import WORK_DIR as LEGACY_ISL_WORK_DIR
from ml.vocabulary import NONE_LABEL, Vocabulary

from ..core.config import REPO_ROOT, Settings
from ..core.errors import AppError, ConflictError, NotFoundError

log = logging.getLogger("signova.image_datasets")
STALE_AFTER_S = 120  # an import with no progress update for this long and no live process = interrupted


def _parse(ts: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(ts) if ts else None
    except ValueError:
        return None


class ImageDatasetService:
    def __init__(self, settings: Settings, vocabulary: Vocabulary):
        self.settings = settings
        self.vocabulary = vocabulary
        self.root = settings.data_dir / "image_datasets"
        self._proc: subprocess.Popen | None = None
        self._id: str | None = None
        self._lock = threading.Lock()

    # ---- paths ------------------------------------------------------------------------------------
    def work_dir(self, dataset_id: str) -> Path:
        if not importer.DATASET_ID_RE.match(dataset_id or ""):
            raise NotFoundError(f"image dataset {dataset_id!r} not found")
        p = self.root / dataset_id
        if not (p / "manifest.json").exists():
            raise NotFoundError(f"image dataset {dataset_id} not found")
        return p

    @staticmethod
    def _read(p: Path, default: Any = None) -> Any:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return default

    # ---- import lifecycle ---------------------------------------------------------------------------
    def running_id(self) -> str | None:
        self._wait_if_finishing()
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._id
            return None

    def _wait_if_finishing(self, timeout: float = 30.0) -> None:
        """An import whose progress already says done/failed is only shutting its interpreter down
        (reported as finished): wait for the process to exit instead of refusing the next action."""
        with self._lock:
            proc, ds = self._proc, self._id
        if proc is None or ds is None or proc.poll() is not None:
            return
        if (self._read(self.root / ds / "progress.json", {}) or {}).get("phase") in ("done", "failed"):
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                log.warning("image import %s reported that it finished but was still running after %.0f s",
                            ds, timeout)

    def start_import(self, req: dict[str, Any]) -> dict:
        root = Path(req["root_path"].strip().strip('"')).expanduser()
        if not root.is_absolute():
            raise AppError("root_path must be an absolute folder path on this computer",
                           code="INVALID_PATH", status_code=422)
        if not root.is_dir():
            raise AppError(f"folder not found: {root}", code="INVALID_PATH", status_code=422)
        self._wait_if_finishing()
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise ConflictError("an image import is already running", code="IMPORT_IN_PROGRESS",
                                    details={"dataset_id": self._id})
            dataset_id = importer.new_dataset_id(req.get("name") or root.name)
            work = self.root / dataset_id
            settings = {"min_detection": req["min_detection_confidence"], "upscale_to": req["upscale_to"],
                        "split_strategy": req["split_strategy"], "seed": req["seed"], "workers": req.get("workers")}
            try:
                importer.prepare(root, self.vocabulary, dataset_id, work, req.get("name"), req.get("mapping") or {},
                                 req["add_missing_signs"], settings,
                                 cache_dirs=[self.root, LEGACY_ISL_WORK_DIR])
            except (ValueError, FileNotFoundError) as exc:
                details = None
                if work.exists():
                    request = self._read(work / "request.json")
                    details = {"classes": (request or {}).get("classes")}
                    shutil.rmtree(work, ignore_errors=True)
                else:
                    try:
                        found = importer.discover(root)
                        details = {"classes": importer.resolve_classes(found["classes"], self.vocabulary,
                                                                       req.get("mapping") or {}, False)}
                    except Exception:
                        pass
                raise AppError(str(exc), code="IMPORT_REJECTED", status_code=422, details=details) from exc
            python = self.settings.training_python or sys.executable
            log_fh = open(work / "import.log", "a", encoding="utf-8")
            try:
                self._proc = subprocess.Popen(
                    [python, "-m", "ml.datasets.isl_images.importer", "--work", str(work)],
                    cwd=str(REPO_ROOT), stdout=log_fh, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            finally:
                log_fh.close()
            self._id = dataset_id
        return self.get(dataset_id)

    def cancel(self, dataset_id: str) -> dict:
        work = self.work_dir(dataset_id)
        with self._lock:
            if self._id != dataset_id or self._proc is None or self._proc.poll() is not None:
                raise NotFoundError(f"no running import for {dataset_id}")
            _kill_tree(self._proc)
            self._proc, self._id = None, None
        manifest = self._read(work / "manifest.json", {})
        manifest["cancelled_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (work / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        return self.get(dataset_id)

    def delete(self, dataset_id: str, training_dataset: str | None = None) -> None:
        work = self.work_dir(dataset_id)
        if self.running_id() == dataset_id:
            raise ConflictError("cancel the running import before deleting it", code="IMPORT_IN_PROGRESS")
        if training_dataset == dataset_id:
            raise ConflictError("a training job is using this dataset", code="TRAINING_IN_PROGRESS")
        shutil.rmtree(work)

    def delete_all(self) -> int:
        if self.running_id():
            raise ConflictError("cancel the running image import first", code="IMPORT_IN_PROGRESS")
        if not self.root.exists():
            return 0
        n = sum(1 for p in self.root.iterdir() if p.is_dir())
        shutil.rmtree(self.root)
        return n

    def shutdown(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                log.warning("Stopping running image import %s on shutdown", self._id)
                _kill_tree(self._proc)

    # ---- queries ----------------------------------------------------------------------------------
    def _status(self, dataset_id: str, work: Path, progress: dict, manifest: dict) -> str:
        phase = progress.get("phase")
        if phase == "done":
            return "succeeded"
        if phase == "failed":
            return "failed"
        if manifest.get("cancelled_at"):
            return "cancelled"
        with self._lock:
            alive = self._id == dataset_id and self._proc is not None and self._proc.poll() is None
        if alive:
            return "running"
        updated = _parse(progress.get("updated_at"))
        if updated and (datetime.now(timezone.utc) - updated).total_seconds() < STALE_AFTER_S:
            return "running"  # started by the CLI or an earlier server process and still progressing
        return "interrupted"

    def get(self, dataset_id: str, min_per_class: int = 10) -> dict:
        work = self.work_dir(dataset_id)
        manifest = self._read(work / "manifest.json", {})
        request = self._read(work / "request.json", {})
        progress = self._read(work / "progress.json", {}) or {}
        report = self._read(work / "import_report.json")
        status = self._status(dataset_id, work, progress, manifest)
        classes = report["classes"] if report else request.get("classes", [])
        # usability can change after import (signs validated later in the Sign Dictionary)
        for c in classes:
            if c.get("gloss"):
                c["usable"] = self.vocabulary.is_usable(c["gloss"])
                if c["usable"] and c.get("reason", "").startswith(f"'{c['gloss']}' is"):
                    c["reason"] = ""
        total = progress.get("total") or 0
        out = {
            "id": dataset_id, "name": manifest.get("name") or dataset_id, "root": manifest.get("root", ""),
            "status": status, "created_at": manifest.get("created_at", ""),
            "finished_at": report.get("generated_at") if report else None,
            "progress": {"phase": progress.get("phase", "queued"), "message": progress.get("message", ""),
                         "done": progress.get("done", 0), "total": total,
                         "percent": round(100.0 * progress.get("done", 0) / total, 1) if total else None},
            "settings": request.get("settings", {}),
            "classes": classes,
            "unmapped_folders": [c["folder"] for c in classes if not c.get("gloss")],
            "totals": report.get("totals", {}) if report else {},
            "split": report.get("split") if report else None,
            "warnings": report.get("warnings", []) if report else [],
            "error": progress.get("message") if status in ("failed",) else
                     ("server restarted or the import process stopped" if status == "interrupted" else None),
            "log_tail": _tail(work / "import.log", 12),
        }
        out["readiness"] = self.readiness_from(out, min_per_class)
        return out

    def list(self, min_per_class: int = 10) -> list[dict]:
        if not self.root.exists():
            return []
        items = []
        for p in sorted(self.root.iterdir(), key=lambda p: p.name, reverse=True):
            if (p / "manifest.json").exists():
                try:
                    items.append(self.get(p.name, min_per_class))
                except NotFoundError:
                    continue
        items.sort(key=lambda d: d["created_at"], reverse=True)
        return items

    def readiness_from(self, d: dict, min_per_class: int) -> dict:
        if d["status"] != "succeeded":
            return {"ready": False, "trainable_labels": [],
                    "reasons": [f"import is {d['status']}; it must finish before training"]}
        trainable, reasons = [], []
        seen: dict[str, int] = {}
        for c in d["classes"]:
            if c.get("gloss"):
                seen[c["gloss"]] = seen.get(c["gloss"], 0) + int((c.get("split") or {}).get("train", 0))
        for gloss, n in sorted(seen.items()):
            if not self.vocabulary.is_usable(gloss):
                reasons.append(f"{gloss}: not a validated Sign Dictionary sign (excluded)")
            elif n < min_per_class:
                reasons.append(f"{gloss}: {n}/{min_per_class} complete training images (excluded)")
            else:
                trainable.append(gloss)
        real = [g for g in trainable if g != NONE_LABEL]
        if len(real) < 2:
            reasons.insert(0, f"need >= 2 validated signs with >= {min_per_class} complete training images each "
                              f"(have {len(real)})")
        return {"ready": len(real) >= 2, "trainable_labels": trainable, "reasons": reasons}

    def readiness(self, dataset_id: str, min_per_class: int) -> dict:
        return self.get(dataset_id, min_per_class)["readiness"]

    def rejected(self, dataset_id: str, category: str | None, limit: int, offset: int) -> dict:
        work = self.work_dir(dataset_id)
        p = work / "rejected.csv"
        if not p.exists():
            return {"items": [], "total": 0, "by_category": {}}
        with open(p, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        by_cat: dict[str, int] = {}
        for r in rows:
            by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        if category:
            rows = [r for r in rows if r["category"] == category]
        for r in rows:
            r["severity"] = importer.REJECT_CATEGORIES.get(r["category"], "rejected")
        return {"items": rows[offset:offset + limit], "total": len(rows), "by_category": by_cat}


def _tail(p: Path, n: int) -> list[str]:
    try:
        return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def _kill_tree(proc: subprocess.Popen) -> None:
    """Terminate the importer AND its MediaPipe worker processes."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
