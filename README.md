# SIGNOVA

**Offline-first, two-way Indian Sign Language (ISL) communication platform.**
SIGNOVA lets an ISL signer and a non-signer talk to each other through:

* **Sign → Voice:** in-browser MediaPipe landmarks → custom ML classifiers you train on your own recordings → confirmed sign tokens → optional local-LLM sentence → speech.
* **Voice → Sign:** local Faster-Whisper speech recognition (English / Tamil) → constrained gloss mapping → playback of validated, licensed sign videos, with clearly labelled text fallbacks.

> **Scope and honesty.** SIGNOVA recognizes **only** the vocabulary you validate, record and train
> (designed for 20–30 signs). It does **not** translate unrestricted ISL. It ships with **no
> pre-trained gesture model, no dataset and no sign videos**, because none of those can be fabricated
> responsibly. The app shows clear "untrained" states and tells you exactly what to do next.

| | |
|---|---|
| Backend | Python 3.10, FastAPI, Uvicorn, Pydantic v2, SQLite/SQLAlchemy |
| Vision | MediaPipe Tasks (hands, pose, face) in the browser; only landmarks reach the backend |
| ML | PyTorch (MLP static + GRU dynamic), scikit-learn metrics, ONNX export, ONNX Runtime (CPU) inference |
| Language | Ollama (`qwen2.5:3b`), schema-constrained JSON validated with Pydantic, deterministic fallback |
| Speech | Faster-Whisper (CPU INT8 by default), browser SpeechSynthesis, optional Windows SAPI TTS |
| Frontend | React + TypeScript + Vite + Tailwind (minimal scaffold and typed integration utilities) |
| Optional | Adaption Labs SDK for language-data optimization / LLM adaptation (disabled by default) |

## Quick start (Windows 11)

Prerequisites: **Python 3.10.x** ([3.10.11 installer](https://www.python.org/downloads/release/python-31011/), tick *Add to PATH*), **Node.js LTS**, Git.

```powershell
git clone <repo> SIGNOVA; cd SIGNOVA
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1      # venv, deps, MediaPipe models, npm, tests
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1                 # backend :8000 + frontend :5173
```

Open http://127.0.0.1:5173. The API docs are at http://127.0.0.1:8000/docs.

Optional local LLM (core recognition works without it):
```powershell
winget install Ollama.Ollama        # or the installer from https://ollama.com/download
ollama pull qwen2.5:3b
```

Optional GPU training: `scripts\setup_windows.ps1 -Cuda` installs the CUDA 12.1 build of PyTorch.
Inference always runs on CPU through ONNX Runtime.

## First-run workflow (from zero to recognizing signs)

1. **Validate signs.** Each candidate in `ml/datasets/vocabulary.json` starts `unvalidated`. Verify the sign form with a qualified ISL signer or an authoritative reference such as the ISLRTC ISL dictionary, then record that:
   ```powershell
   curl -X POST http://127.0.0.1:8000/api/vocabulary/HELLO/validation -H "Content-Type: application/json" `
        -d '{"status":"validated","validated_by":"<name>","reference":"<dictionary URL / video id>","motion":"dynamic"}'
   ```
2. **Record samples.** In the Training Studio (or with `python -m ml.collection.collect`), record ≥10 samples per sign from **≥3 different people**. Optionally record `_NONE` (resting / non-sign hands) to strengthen unknown-gesture rejection.
3. **Train.** Click *Train* in the Studio, or run `python -m ml.training.train_static` / `train_dynamic`.
4. **Review metrics.** Check accuracy, macro-F1, the confusion matrix, per-class scores and latency. If fewer than 3 signers were recorded, the metrics are flagged as *not signer-independent*.
5. **Deploy explicitly.** Click *Deploy* or call `POST /api/models/{id}/deploy {"confirm": true}`. Roll back any time.
6. **(Voice → Sign) add sign videos** you own or are licensed to use. List them in `assets/signs/manifest.json` or upload them through the API, then validate each one.

## Repository layout

```
backend/app/        FastAPI app: api/ (routers), services/ (domain logic), schemas/ (contract), db/, core/
backend/tests/      pytest suite (unit, API, WebSocket, end-to-end training)
frontend/           minimal React scaffold + src/lib integration utilities (production UI built separately)
ml/preprocessing/   landmark schema, feature extraction, augmentation, signer-independent splits
ml/datasets/        vocabulary.json, dataset store + versioning (data in ml/datasets/local, git-ignored)
ml/collection/      offline OpenCV + MediaPipe recording tool
ml/training/        static MLP / dynamic GRU training, calibration, ONNX export
ml/evaluation/      evaluation reports, latency benchmarks, model comparison
ml/models/          model registry + ONNX inference interface (weights in ml/models/runs, git-ignored)
integrations/       ollama/ (local LLM client + prompts), adaption/ (Adaption Labs adapter + data pipeline)
assets/signs/       sign asset library + manifest.json
docs/               ARCHITECTURE, API_CONTRACT, ML_PIPELINE, FRONTEND_HANDOFF, IMPLEMENTATION_STATUS, PRIVACY
scripts/            setup, launch, test, asset download, OpenAPI export
```

## Tests

```powershell
scripts\run_tests.ps1          # fast suite
scripts\run_tests.ps1 -Slow    # also trains small models end-to-end on synthetic TEST fixtures
scripts\run_tests.ps1 -All     # also downloads Whisper once and transcribes real (synthesized) speech
```

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, data flow, design decisions
* [docs/API_CONTRACT.md](docs/API_CONTRACT.md): REST + WebSocket contract for the frontend
* [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md): collection, features, training, evaluation, export commands
* [docs/FRONTEND_HANDOFF.md](docs/FRONTEND_HANDOFF.md): integration utilities and UI rules
* [docs/PRIVACY.md](docs/PRIVACY.md): what is stored, where, and how to delete it
* [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md): completed / tested / incomplete / blocked

## License

Project code: choose a license before publishing. Sign assets keep their own licenses, recorded per asset.
