"""Speech recognition (Faster-Whisper, CPU INT8 by default) and optional local TTS.

Audio is processed in memory and never written to disk or sent anywhere.
"""
from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import AppError, ServiceUnavailableError

log = logging.getLogger("signova.speech")
SAMPLE_RATE = 16000


class SpeechService:
    def __init__(self, model: str, device: str, compute_type: str, beam_size: int, vad: bool,
                 languages: list[str], max_bytes: int, max_seconds: float, download_root: Path,
                 tts_backend: str = "disabled"):
        self.model_name = model
        self.device_pref = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad = vad
        self.languages = languages
        self.max_bytes = max_bytes
        self.max_seconds = max_seconds
        self.download_root = Path(download_root)
        self.tts_backend = tts_backend
        self._model = None
        self._device_used: str | None = None
        self._load_error: str | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()  # one transcription at a time (bounded memory)

    # ---- model lifecycle ------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        try:
            import faster_whisper  # noqa: F401
            installed = True
        except ImportError:
            installed = False
        return {
            "installed": installed,
            "model": self.model_name,
            "loaded": self._model is not None,
            "device": self._device_used or self.device_pref,
            "compute_type": self.compute_type,
            "languages": self.languages,
            "load_error": self._load_error,
            "tts_backend": self.tts_backend,
        }

    def _load(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise ServiceUnavailableError("faster-whisper is not installed (pip install -r requirements.txt)",
                                              code="ASR_UNAVAILABLE") from exc
            attempts: list[tuple[str, str]] = []
            if self.device_pref in ("cuda", "auto"):
                attempts.append(("cuda", "float16" if self.compute_type == "int8" else self.compute_type))
            attempts.append(("cpu", "int8" if self.device_pref != "cpu" else self.compute_type))
            last_exc: Exception | None = None
            for device, ctype in attempts:
                try:
                    t0 = time.perf_counter()
                    self._model = WhisperModel(self.model_name, device=device, compute_type=ctype,
                                               download_root=str(self.download_root))
                    self._device_used = f"{device}/{ctype}"
                    self._load_error = None
                    log.info("Loaded Whisper %s on %s in %.1fs", self.model_name, self._device_used,
                             time.perf_counter() - t0)
                    return self._model
                except Exception as exc:  # CUDA libs missing, download failure, ...
                    last_exc = exc
                    log.warning("Whisper load failed on %s/%s: %s", device, ctype, exc)
            self._load_error = f"{type(last_exc).__name__}: {last_exc}"
            raise ServiceUnavailableError(
                "Speech model could not be loaded. The first run downloads the model from Hugging Face "
                f"(needs internet once). Details: {self._load_error}", code="ASR_UNAVAILABLE")

    # ---- audio ------------------------------------------------------------------------------
    def decode(self, data: bytes) -> np.ndarray:
        if not data:
            raise AppError("empty audio upload", code="INVALID_AUDIO")
        if len(data) > self.max_bytes:
            raise AppError(f"audio too large (max {self.max_bytes // 1_000_000} MB)", code="PAYLOAD_TOO_LARGE",
                           status_code=413)
        try:
            from faster_whisper.audio import decode_audio

            audio = decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE)
        except Exception as exc:
            raise AppError("could not decode audio; send WAV, WebM/Opus, OGG, MP3 or M4A", code="INVALID_AUDIO",
                           details=type(exc).__name__) from exc
        if audio.size == 0:
            raise AppError("audio contains no samples", code="INVALID_AUDIO")
        return audio.astype(np.float32)

    @staticmethod
    def preprocess(audio: np.ndarray) -> tuple[np.ndarray, dict]:
        """Remove DC offset, peak-normalize, report loudness."""
        audio = audio - float(np.mean(audio))
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
        if peak > 1e-4:
            audio = audio * (0.95 / peak)
        return audio.astype(np.float32), {"peak": peak, "rms": rms}

    def transcribe(self, data: bytes, language: str | None) -> dict[str, Any]:
        t0 = time.perf_counter()
        if language is not None and language not in self.languages:
            raise AppError(f"language must be one of {self.languages} or 'auto'", code="UNSUPPORTED_LANGUAGE")
        audio = self.decode(data)
        duration = audio.size / SAMPLE_RATE
        if duration < 0.3:
            raise AppError("audio too short (min 0.3 s)", code="INVALID_AUDIO")
        if duration > self.max_seconds:
            raise AppError(f"audio too long (max {self.max_seconds:.0f} s)", code="INVALID_AUDIO")
        audio, stats = self.preprocess(audio)
        warnings: list[str] = []
        base = {"duration_s": round(duration, 2), "model": self.model_name}
        if stats["rms"] < 1e-3:
            return {**base, "text": "", "language": language, "language_probability": None, "segments": [],
                    "device": self._device_used or self.device_pref,
                    "warnings": ["no speech detected (audio is silent)"],
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        model = self._load()
        with self._infer_lock:
            segments_iter, info = model.transcribe(
                audio, language=language, beam_size=self.beam_size, vad_filter=self.vad,
                condition_on_previous_text=False,
            )
            segments = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                        for s in segments_iter]
        detected = info.language
        if language is None and detected not in self.languages:
            warnings.append(f"detected language '{detected}' is not supported for sign translation "
                            f"(supported: {self.languages})")
        text = " ".join(s["text"] for s in segments).strip()
        if not text:
            warnings.append("no speech recognized")
        return {**base, "text": text, "language": detected,
                "language_probability": round(float(info.language_probability), 3),
                "segments": segments, "device": self._device_used or "", "warnings": warnings,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    # ---- optional local TTS (Windows SAPI via PowerShell, no extra dependency) --------------------
    def synthesize(self, text: str, language: str) -> bytes:
        if self.tts_backend == "disabled":
            raise ServiceUnavailableError(
                "Backend TTS is disabled; use the browser SpeechSynthesis API (default) or set SIGNOVA_TTS_BACKEND=sapi "
                "on Windows.", code="TTS_DISABLED")
        if self.tts_backend == "sapi":
            if sys.platform != "win32":
                raise ServiceUnavailableError("SAPI TTS is only available on Windows", code="TTS_UNAVAILABLE")
            with tempfile.TemporaryDirectory() as tmp:
                txt = Path(tmp) / "in.txt"
                wav = Path(tmp) / "out.wav"
                txt.write_text(text, encoding="utf-8")
                q = lambda p: str(p).replace("'", "''")  # noqa: E731 - PowerShell single-quote escaping
                # The text itself is read from a file, never interpolated into the command line.
                script = (
                    "Add-Type -AssemblyName System.Speech;"
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                    f"$c = [IO.File]::ReadAllText('{q(txt)}', [Text.Encoding]::UTF8);"
                    f"$s.SetOutputToWaveFile('{q(wav)}'); $s.Speak($c); $s.Dispose()"
                )
                try:
                    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                                   check=True, capture_output=True, timeout=60,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                except (subprocess.SubprocessError, OSError) as exc:
                    raise ServiceUnavailableError(f"SAPI synthesis failed: {type(exc).__name__}",
                                                  code="TTS_FAILED") from exc
                if not wav.exists() or wav.stat().st_size < 100:
                    raise ServiceUnavailableError("SAPI produced no audio", code="TTS_FAILED")
                if language == "ta":
                    log.info("SAPI used default voice for Tamil text; a Tamil voice may not be installed")
                return wav.read_bytes()
        raise ServiceUnavailableError(f"unknown TTS backend {self.tts_backend}", code="TTS_UNAVAILABLE")


os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
