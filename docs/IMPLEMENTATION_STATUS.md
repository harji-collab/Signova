# Implementation Status

_Updated 2026-12-20: backend, ML pipeline and integrations complete; frontend merged from Antigravity; first real ISL model (alphabet + numbers) deployed; bulk image-dataset import + static training added to the Training Studio._

Legend: **Done+Tested** means implemented and covered by automated tests that pass. **Done** means implemented and smoke-checked, with no dedicated automated test. **Blocked** means the feature needs input from you or external software.

**Test suite:** `scripts\run_tests.ps1 -All` → **90 passed** (including end-to-end training, image import → train → ONNX → live prediction, real MediaPipe on images, and a real Faster-Whisper transcription). Frontend: `npm run build` and `npx vitest run` (6 passed).

| Area | Status | Notes |
|---|---|---|
| Repo structure, pinned deps, .gitignore, .env.example | Done | `pip check` clean on Python 3.10.11 / Windows 11 |
| Backend config, error envelope, SQLite DB | Done+Tested | |
| Health / system status with setup steps | Done+Tested | Every component reports an honest readiness state |
| Landmark schema, validation, feature extraction, mirroring | Done+Tested | Single feature pipeline shared by training and serving |
| Augmentation, signer-independent splits, dataset store + immutable versions | Done+Tested | |
| Validation-gated vocabulary (64 entries) | Done+Tested | The 35 FS_/NUM_ entries are validated against the dataset folder labels only, not by an ISL signer. The 29 word/phrase signs are still unvalidated, including the new phrase entry `NEED_WATER` ("I need water"). Entries can carry an exact `speech` text (HELLO "Hello", THANK_YOU "Thank you", NEED_WATER "I need water"). |
| Offline collection tool (OpenCV + MediaPipe Python) | Done+Tested (non-camera parts) | Extractor, handedness and validation gate tested. **The live webcam loop has not been run automatically.** Try it once with a camera. |
| Dataset CLI (stats, list, delete, version, validate, reject) | Done+Tested | |
| Training: static MLP, dynamic GRU, class weights, early stopping, temperature calibration | Done+Tested | Tested end-to-end on synthetic test fixtures; real models trained from the ISL image dataset (below). |
| ONNX export with parity check, CPU ONNX Runtime inference | Done+Tested | |
| Evaluation (macro-F1, per-class, confusion, ECE, latency, size), model comparison | Done+Tested | |
| Model registry: candidate → explicit deploy → rollback | Done+Tested | The server also picks up CLI deploys live |
| Training job API (subprocess, progress, cancel, stale-job recovery) | Done+Tested | |
| Recognition engine (segmentation, smoothing, calibrated decisions, unknown rejection, duplicates, no-hand, rest zone) | Done+Tested | Tested with fake classifiers and with a real trained ONNX model over WebSocket |
| Sentence buffer + WebSocket protocol (backpressure, single session) | Done+Tested | |
| Sign to Voice automatic speech (offline browser voice; spoken once, no repeats; spelled words spoken when the hands are lowered or Space is pressed; automatic word break) | Done+Tested | `backend/app/services/recognition/speech.py`, `backend/tests/test_speech_guard.py`. Smoke-checked with the deployed ISL model on real test-split hand landmarks held still ("HI" → spoken "Hi", "25" → "25"). Word signs (HELLO, THANK_YOU, NEED_WATER) are only spoken once a dynamic model for them is trained, validated and deployed. **Not yet tried in a browser with a webcam.** |
| Faster-Whisper transcription | Done+Tested | English verified on CPU INT8 (`small`, about 14 s first load, under 1 s for 5 s of audio). **Tamil is untested:** no Tamil test audio is available. |
| Ollama client + gloss↔text with strict verification and fallback | Done+Tested (mocked) | **Blocked:** Ollama is not installed on this machine. The deterministic fallback is used. |
| Sign asset registry + playback plan + labelled fallbacks | Done+Tested | **Blocked on you:** no licensed sign videos are included |
| Feedback, review queue, personalization, calibration | Done+Tested | |
| Adaption Labs adapter (official SDK 0.21.0), quality pipeline, held-out chrF evaluation | Done+Tested (offline paths) | **Blocked:** needs an API key and `consent_external_upload`. Remote calls have not been exercised. |
| Privacy summary + scoped deletion | Done+Tested | See `docs/PRIVACY.md` |
| ISL alphabet/number model (35 classes, image dataset) | Done+Tested | `static-v001-isl-alnum-mlp-20261219-210714` deployed: 99.71% held-out accuracy on images with complete landmarks, macro-F1 0.9938, **not signer-independent**. Accuracy on external images from other signers is very low. See `docs/reports/isl_images/REPORT.md`. **The live webcam comparison has not been run yet.** |
| Bulk image-dataset import (folder → Sign Dictionary mapping, invalid/duplicate/conflict rejection, MediaPipe 1–2 hands, failed-detection report, leakage-safe split) | Done+Tested | `ml/datasets/isl_images/importer.py`, `POST /api/datasets/images/import`, Training Studio panel. `backend/tests/test_image_import.py` (12 tests). See `docs/IMAGE_DATASET_TRAINING.md`. Full dataset: 42,745 images imported in 71 s (landmarks reused from cache). |
| Static MLP training from an imported image dataset (CUDA, early stopping, val P/R/F1 per epoch, ONNX + `labels.json`, registry) | Done+Tested | `static-v002-img-20261220-033926` is a **candidate, not deployed**. Metrics are identical to v001 (same data, split and seed). |
| Training Studio: image import, evaluation report (P/R/F1, confusion matrix, rejection rates) | Done (type-checked, built) | Additive frontend change: `ImageDatasetImport.tsx`, `EvaluationReport.tsx`. **Not yet checked visually in a browser.** |
| MobileNetV3-Small comparison model | Done | Registered as comparison-only kind `image`; it cannot be deployed. |
| Unknown-sign gate, two-hand rule, hold agreement, hold duration, space token | Done+Tested | `backend/tests/test_isl_alnum.py` |
| GPU training | Done | `torch 2.5.1+cu121` is installed in `.venv`. Both ISL models were trained on the RTX 3050. GPU Whisper is still untested. |
| Frontend (Antigravity UI, merged in `0a181c5`) | Done | Antigravity owns the design. Later backend-driven additions are listed in `docs/FRONTEND_HANDOFF.md` §7 |
| Docs | Done | ARCHITECTURE, API_CONTRACT v0.4.0 (+ openapi.json), ML_PIPELINE, IMAGE_DATASET_TRAINING, FRONTEND_HANDOFF, PRIVACY |

## What only you can provide

1. **Sign validation.** A qualified ISL signer or an authoritative reference confirms each sign form (`dataset_cli validate`).
2. **Recordings.** At least 10 samples per sign from at least 3 consenting people, plus optional `_NONE` samples.
3. **Sign videos** for Voice → Sign that you own or are licensed to use, with source and license recorded.
4. **Optional:** install Ollama (`winget install Ollama.Ollama`, then `ollama pull qwen2.5:3b`) for natural sentences.
5. **Optional:** an Adaption Labs API key, if you want remote language-data adaptation.

## Known limitations

* Isolated-sign recognition of a small vocabulary only: currently A–Z and 1–9 as static hand-shapes, from one signer. This is not general ISL translation.
* Non-manual grammar (facial expression, mouthing) is only partially captured and not modelled linguistically.
* Metrics are only meaningful once they come from your own data, ideally with signer-independent splits.
