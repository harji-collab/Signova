# Implementation Status

_Checkpoint 1: foundation and API contracts (2026-12-20)._

Legend: **Done+Tested** means implemented and covered by automated tests that pass. **Done** means implemented and smoke-checked, with no dedicated automated test. **In progress** means not yet implemented. **Blocked** needs external input.

| Area | Status | Notes |
|---|---|---|
| Repo structure, pinned deps, .gitignore, .env.example | Done | Python deps installed and `pip check` clean on Python 3.10.11 / Windows 11. |
| Backend config, error envelope, SQLite DB | Done+Tested | |
| Health / system status with setup steps | Done+Tested | |
| Landmark schema, validation, feature extraction, mirroring | Done+Tested | |
| Augmentation, signer-independent splits, dataset store + versions | Done+Tested | |
| Validation-gated vocabulary (28 candidate signs) | Done+Tested | **Blocked on you:** signs must be validated by a qualified ISL signer or reference. |
| Recognition engine (segmentation, smoothing, calibration-aware decisions, unknown rejection, duplicates, no-hand) | Done+Tested | Tested with fake classifiers and synthetic geometry. |
| Sentence buffer + WebSocket protocol (backpressure, single session) | Done+Tested | |
| Model registry (deploy / rollback) + ONNX inference interface | Done | End-to-end test lands with the training scripts. |
| Training job orchestration API | Done+Tested (readiness gate) | |
| Training scripts (static MLP, dynamic GRU), evaluation, ONNX export, offline collection CLI | **In progress** | Next phase. |
| Ollama client + gloss↔text with strict verification | Done+Tested | Tested against a mocked Ollama. **Blocked:** Ollama not installed on this machine. |
| Faster-Whisper transcription | Done+Tested (error paths) | Real transcription test pending. |
| Sign asset registry + playback plan + fallbacks | Done+Tested | **Blocked on you:** no licensed sign videos are included. |
| Feedback, review queue, personalization, calibration | Done+Tested | |
| Adaption Labs adapter (official SDK 0.21.0, verified signatures) | Done (disabled path tested) | **Blocked:** needs an API key and your consent. |
| Privacy summary + deletion | Done+Tested | |
| Frontend scaffold + typed utilities | Done | Type-checks and builds. Proxy, WebSocket and local MediaPipe assets smoke-tested. Webcam not exercised automatically. |
| API contract | Done | `docs/API_CONTRACT.md`, `docs/openapi.json` |
