# Implementation Status

_Updated 2026-12-20: backend, ML pipeline and integrations complete; frontend handed to Antigravity; first real ISL model (alphabet + numbers) deployed._

Legend: **Done+Tested** means implemented and covered by automated tests that pass. **Done** means implemented and smoke-checked, with no dedicated automated test. **Blocked** means the feature needs input from you or external software.

**Test suite:** `scripts\run_tests.ps1 -All` → **43 passed** (including end-to-end training and a real Faster-Whisper transcription).

| Area | Status | Notes |
|---|---|---|
| Repo structure, pinned deps, .gitignore, .env.example | Done | `pip check` clean on Python 3.10.11 / Windows 11 |
| Backend config, error envelope, SQLite DB | Done+Tested | |
| Health / system status with setup steps | Done+Tested | Every component reports an honest readiness state |
| Landmark schema, validation, feature extraction, mirroring | Done+Tested | Single feature pipeline shared by training and serving |
| Augmentation, signer-independent splits, dataset store + immutable versions | Done+Tested | |
| Validation-gated vocabulary (63 entries) | Done+Tested | The 35 FS_/NUM_ entries are validated against the dataset folder labels only, not by an ISL signer. The 28 word signs are still unvalidated. |
| Offline collection tool (OpenCV + MediaPipe Python) | Done+Tested (non-camera parts) | Extractor, handedness and validation gate tested. **The live webcam loop has not been run automatically.** Try it once with a camera. |
| Dataset CLI (stats, list, delete, version, validate, reject) | Done+Tested | |
| Training: static MLP, dynamic GRU, class weights, early stopping, temperature calibration | Done+Tested | Tested end-to-end on synthetic test fixtures. No real ISL model exists yet. |
| ONNX export with parity check, CPU ONNX Runtime inference | Done+Tested | |
| Evaluation (macro-F1, per-class, confusion, ECE, latency, size), model comparison | Done+Tested | |
| Model registry: candidate → explicit deploy → rollback | Done+Tested | The server also picks up CLI deploys live |
| Training job API (subprocess, progress, cancel, stale-job recovery) | Done+Tested | |
| Recognition engine (segmentation, smoothing, calibrated decisions, unknown rejection, duplicates, no-hand, rest zone) | Done+Tested | Tested with fake classifiers and with a real trained ONNX model over WebSocket |
| Sentence buffer + WebSocket protocol (backpressure, single session) | Done+Tested | |
| Faster-Whisper transcription | Done+Tested | English verified on CPU INT8 (`small`, about 14 s first load, under 1 s for 5 s of audio). **Tamil is untested:** no Tamil test audio is available. |
| Ollama client + gloss↔text with strict verification and fallback | Done+Tested (mocked) | **Blocked:** Ollama is not installed on this machine. The deterministic fallback is used. |
| Sign asset registry + playback plan + labelled fallbacks | Done+Tested | **Blocked on you:** no licensed sign videos are included |
| Feedback, review queue, personalization, calibration | Done+Tested | |
| Adaption Labs adapter (official SDK 0.21.0), quality pipeline, held-out chrF evaluation | Done+Tested (offline paths) | **Blocked:** needs an API key and `consent_external_upload`. Remote calls have not been exercised. |
| Privacy summary + scoped deletion | Done+Tested | See `docs/PRIVACY.md` |
| ISL alphabet/number model (35 classes, image dataset) | Done+Tested | `static-v001-isl-alnum-mlp-20261219-210714` deployed: 99.71% held-out accuracy on images with complete landmarks, macro-F1 0.9938, **not signer-independent**. Accuracy on external images from other signers is very low. See `docs/reports/isl_images/REPORT.md`. **The live webcam comparison has not been run yet.** |
| MobileNetV3-Small comparison model | Done | Registered as comparison-only kind `image`; it cannot be deployed. |
| Unknown-sign gate, two-hand rule, hold agreement, hold duration, space token | Done+Tested | `backend/tests/test_isl_alnum.py` |
| GPU training | Done | `torch 2.5.1+cu121` is installed in `.venv`. Both ISL models were trained on the RTX 3050. GPU Whisper is still untested. |
| Frontend scaffold + typed utilities | Done (checkpoint `9ecdc72`) | Antigravity owns the frontend from here on |
| Docs | Done | ARCHITECTURE, API_CONTRACT (+ openapi.json), ML_PIPELINE, FRONTEND_HANDOFF, PRIVACY |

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
