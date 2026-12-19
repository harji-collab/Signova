# SIGNOVA Architecture

## 1. System overview

```
 Browser (React, built separately)                      Backend (FastAPI, single process)
 ┌───────────────────────────────┐   landmarks only    ┌──────────────────────────────────────────┐
 │ Webcam → MediaPipe Tasks WASM │ ── /ws/recognition ─▶│ RecognitionSession (1 active session)    │
 │  hands + pose + face subset   │ ◀─ predictions ───── │  bounded queue → RecognitionEngine       │
 │ Mic → MediaRecorder (WAV/webm)│ ── /api/speech ────▶ │   features.py (shared with training)     │
 │ SpeechSynthesis (TTS)         │                      │   ONNX Runtime classifiers (CPU)         │
 │ Sign video player             │ ◀─ /media/signs ──── │  SentenceBuffer                          │
 └───────────────────────────────┘                      │ Services: language, speech, assets,      │
                                                        │  datasets, training, models, feedback,   │
                                                        │  users, adaptation, privacy              │
                                                        └──────┬───────────────┬───────────────────┘
                                                               │               │ optional, local
                                              SQLite + files   │               ▼
                                              (data/, ml/…)    │      Ollama (qwen2.5:3b) :11434
                                                               │ optional, consented, remote
                                                               ▼
                                                     Adaption Labs SDK (disabled by default)
```

Design rules:

* **Video never leaves the browser.** Only landmark coordinates (JSON, capped at `max_frame_bytes`) are sent to the backend. The offline collector also stores landmarks only.
* **Training and serving share one feature pipeline.** `ml/preprocessing/features.py` is the single implementation, which prevents train/serve skew. Every model stores the `FeatureConfig` fingerprint it was trained with, and the server refuses to compare or serve models with mismatched features.
* **Nothing is fabricated.** No weights, datasets or sign videos are bundled. Every component reports a real readiness state (`/api/system/status`) along with setup steps.
* **Optional components degrade gracefully.** These are Ollama, Faster-Whisper, Adaption Labs and the sign assets. Core sign recognition needs none of them.

## 2. Backend layout

| Layer | Path | Responsibility |
|---|---|---|
| Config | `backend/app/core/config.py` | `Settings` (env prefix `SIGNOVA_`, `.env`), all thresholds and paths |
| Errors | `backend/app/core/errors.py` | `AppError` hierarchy → `{"error":{"code","message","details"}}` envelope |
| DB | `backend/app/db/` | SQLAlchemy 2 models: profiles, sign assets, feedback, language examples, training/adaptation jobs |
| Schemas | `backend/app/schemas/` | Pydantic v2 request/response models. This is the contract (`docs/API_CONTRACT.md`, `docs/openapi.json`) |
| API | `backend/app/api/` | Thin routers; dependency injection via `deps.py` → `Services` container |
| Services | `backend/app/services/` | Domain logic. `container.py` wires everything and owns system status, privacy and deletion |
| App | `backend/app/main.py` | `create_app(settings)` factory, lifespan (DB init, asset sync, stale-job recovery), CORS, `/media/signs` |

`create_app(settings)` takes an explicit settings object, so tests run fully isolated in temporary directories.

## 3. Sign → Voice pipeline

1. **Capture (browser):** MediaPipe Hand/Pose/Face Landmarker runs at 15–30 FPS. The client sends `{"type":"frame", "frame": {t, left_hand, right_hand, pose, face}}`. Hands are the signer's *anatomical* hands; the frontend utilities resolve handedness using the pose wrists.
2. **Transport:** `/ws/recognition` feeds a bounded `asyncio.Queue`. When it is full, the oldest frame is dropped (backpressure) and the client is told how many frames were dropped. Only one recognition session is active at a time. A new connection supersedes the old one (close code 4001), so the camera and model are never contended.
3. **Engine** (`services/recognition/engine.py`) is a per-frame state machine:
   * `no_hands`: no hand detected. Resets duplicate suppression.
   * `resting`: hands inside the user's calibrated rest zone, or lowered.
   * `tracking` → `holding`: motion energy (stride-3 hand-landmark speed, in shoulder-widths per second, so FPS-independent and robust to jitter) stays below `still_speed` for `static_hold_frames`. The **static MLP** classifies once per hold.
   * `moving`: motion above `moving_speed` starts a dynamic segment. The segment ends when motion settles into a hold (`end_hold_frames`), when the hands are lowered, or when `dynamic_max_frames` is reached. The **dynamic GRU** then classifies the segment.
   * **Decision rule:** `accepted` if the calibrated top probability is ≥ `accept_threshold` (0.85) and the margin over the runner-up is ≥ `min_margin` (0.2). `uncertain` if ≥ `uncertain_threshold` (0.55), which the user must confirm. Otherwise `unknown`. The `_NONE` class is always rejected. Labels that are not validated or not allowed are masked out. Each user's `threshold_offset` shifts the thresholds.
   * **Duplicate prevention:** the same accepted gloss within `duplicate_window_ms` (1500) is suppressed unless the hands were reset in between.
4. **Sentence buffer:** accepted tokens are appended automatically, and uncertain tokens only after confirmation. Supported edits are insert, delete, replace, undo and clear, with a bounded length.
5. **Gloss → text** (`services/language.py`): Ollama returns schema-constrained JSON, which is validated with Pydantic and then *verified*. Every gloss must be represented, and for English no untraceable content words may be added. If verification fails, or Ollama is disabled or unavailable, deterministic literal rendering is used instead. User-confirmed meaning is never silently overwritten.
6. **Speech:** browser `SpeechSynthesis`, or optionally Windows SAPI via `/api/speech/synthesize`.

## 4. Voice → Sign pipeline

1. `POST /api/speech/transcribe`: the size and duration of the upload are checked. Audio is decoded with PyAV (bundled with faster-whisper; no ffmpeg needed) and checked for silence. **Faster-Whisper** (default `small`, CPU INT8) transcribes it, using VAD and a language of `en`, `ta` or auto-detect. The model loads lazily, falls back from CUDA to CPU, and its absence is reported honestly.
2. `POST /api/translation/text-to-gloss`: rule-based mapping onto the **validated vocabulary only**. Ollama is optional and may only choose from that vocabulary. Words without a sign become fingerspelling (`FS_A`–`FS_Z`) or text fallbacks.
3. **Playback plan:** each gloss resolves to a *validated* asset in the sign asset registry (`assets/signs/manifest.json` plus uploads; each asset records gloss, language, source, license, duration, path and validation status). Unvalidated or missing assets become labelled fallbacks (fingerspelling letters, `text_fallback`). Fallbacks are never presented as real signs.

## 5. ML lifecycle

See `docs/ML_PIPELINE.md`. In summary: validated vocabulary → landmark samples (browser Studio or `ml.collection.collect`) → immutable dataset version (`vNNNN`, sha256 per sample) → signer-independent split → augmentation (train split only) → MLP or GRU → temperature calibration → ONNX export with parity check → registered as a **candidate** with metadata and evaluation → explicit **deploy** → rollback.

Training runs as a **subprocess** (`services/training.py`), which keeps the API responsive. One job runs at a time and progress is written to a JSON file. Jobs left in `running` after a crash are marked `failed` at startup.

## 6. Data stores

| Data | Location | Git |
|---|---|---|
| SQLite DB (profiles, feedback, assets, jobs) | `data/signova.db` | ignored |
| Landmark samples + dataset versions | `ml/datasets/local/{samples,versions}` | ignored |
| Vocabulary + validation records | `ml/datasets/vocabulary.json` | tracked |
| Model runs (`model.onnx`, `model.pt`, metadata, evaluation) | `ml/models/runs/<model_id>/` | ignored |
| Model registry | `ml/models/registry.json` | ignored |
| Whisper model cache | `data/whisper/` | ignored |
| Adaption exports | `data/adaption_exports/` | ignored |
| Uploaded sign videos | `assets/signs/uploads/` | ignored |
| MediaPipe `.task` models + WASM | `frontend/public/mediapipe/` | ignored (downloaded by setup) |

All writes that matter (vocabulary, registry, dataset versions, samples) are atomic: written to a temp file, then `os.replace`.

## 7. Integrations

* **Ollama** (`integrations/ollama/`) uses `GET /api/tags` (availability and model check) and `POST /api/chat` with `format` set to a JSON schema and `stream:false`. Requests use timeouts. The integration can be disabled with `SIGNOVA_LLM_ENABLED=false`.
* **Adaption Labs** (`integrations/adaption/`) uses the official `adaption` SDK 0.21.0. The exact calls are listed in `docs/API_CONTRACT.md` and `integrations/adaption/provider.py`. It is used only for *language data* (gloss → sentence pairs) and is disabled unless an API key is configured. Uploads require the user's `consent_external_upload`. The landmark gesture classifiers are **not** sent to Adaption, because the provider does not support that model type. Evaluation uses a held-out split that is never uploaded, scored with chrF + exact match, comparing base and adapted models.

## 8. Reliability

* Bounded queues and buffers everywhere: WebSocket queue, sentence buffer, segment length, audio size and duration, upload sizes.
* One webcam/recognition session at a time. Resources are released on disconnect.
* Every optional dependency is lazily imported and reported in status instead of crashing.
* Consistent error envelope with stable `code` values the UI can switch on.
* Settings come from the environment with safe defaults; see `.env.example`. `require_confirmation=true` makes every prediction need user confirmation.

## 9. Known limitations

* Recognizes only the vocabulary you validate, record and train. This is not general ISL translation.
* Signer-independent metrics need ≥3 signers. With fewer, results are flagged.
* Recognition is isolated-sign: continuous signing is segmented by holds and pauses, not by a sequence model over sentences.
* Facial grammar and non-manual markers are only partially captured (17 face points) and not modelled linguistically.
* Tamil speech recognition quality depends on Whisper `small`. `medium` is more accurate but slower on CPU.
