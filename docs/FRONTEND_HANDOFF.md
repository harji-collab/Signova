# Frontend Handoff (for the production UI team)

The repository ships a **minimal functional scaffold** (`frontend/`) with **typed integration utilities**.
The production UI is built separately, in its own Git worktree. This document covers what you can
reuse, the rules the UI must follow, and how to run everything locally.

## 1. Run the stack

```powershell
# one-time
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# every time (opens two windows: API on :8000, Vite on :5173)
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
```

* API docs: http://127.0.0.1:8000/docs. The contract is in `docs/API_CONTRACT.md` and the spec in `docs/openapi.json`.
* The Vite dev server proxies `/api`, `/ws` and `/media/signs` to the backend. Do **not** proxy the bare `/media` prefix, because it would also capture `/mediapipe/*` static files.
* MediaPipe runtime and models are served locally from `frontend/public/mediapipe/` (WASM is copied on `npm install`; models come from `scripts/download_assets.py`). If they are missing, the code falls back to the CDN.

## 2. Reusable modules (`frontend/src/lib/`)

| File | Purpose | Notes |
|---|---|---|
| `types.ts` | TypeScript mirror of every request, response and WebSocket message | Keep in sync with `docs/API_CONTRACT.md`. |
| `api.ts` | Typed REST client, `ApiError {status, code, message, details}` | Branch on `code`, not on message text. |
| `recognitionSocket.ts` | `/ws/recognition` client: reconnect with backoff, heartbeat, `sendFrame()` drops frames when congested, handles `4001` superseded | Create one per Sign→Voice page and `close()` it on unmount. |
| `landmarks.ts` | `LandmarkExtractor`: MediaPipe Hand + Pose + Face (VIDEO mode), GPU delegate with CPU fallback, handedness resolution, 17-point face subset | Feed the **unmirrored** `<video>`. Mirror only the display. |
| `media.ts` | `media` singleton: one camera stream app-wide, mic acquire/release, released on `pagehide`, error codes `PERMISSION_DENIED`/`NO_DEVICE`/`DEVICE_BUSY`/`INSECURE_CONTEXT`/`UNSUPPORTED` | Never call `getUserMedia` directly. |
| `useLandmarkStream.ts` | React hook: camera + throttled extraction loop. Releases the camera on unmount, on `stop()` and when the tab is hidden | `owner` string identifies the page that holds the camera. |
| `speech.ts` | `speak(text, lang)` (cancels current speech) and `enqueueSpeech(text, lang)` (queues, used for automatic speech) through browser SpeechSynthesis, and `AudioRecorder` (MediaRecorder, releases the mic on stop) | Tamil voices depend on the OS. |

The scaffold pages (`src/pages/*`) show working wiring for each flow. Treat them as reference
implementations, not as design.

## 3. UI requirements that come from the product rules

1. **No fake intelligence.** Show untrained, unavailable or disabled states from `/api/system/status` and `/api/models`, including their `setup_steps`. Never show demo predictions, metrics or videos as real.
2. **Uncertain predictions need explicit confirmation.** Render `candidate.alternatives` as choices and include a "none of these" option (`dismiss`).
3. **Confirmed signs are the source of truth.** When `gloss-to-text` returns `is_inferred: true`, label the sentence as an AI suggestion and keep the confirmed tokens and `literal_text` visible. Users must be able to speak the literal version.
4. **Fallbacks are not signs.** A `text_fallback` playback item must look different from a sign video and must show its `notice`. Fingerspelling items show their notice too.
5. **Licensing.** Show `attribution` and `license` for every played asset.
6. **Supported vocabulary.** Make the validated vocabulary discoverable, for example with "What can I sign?". Never claim unrestricted ISL translation. The text is available in `GET /api/system/status` → `limitations`.
7. **Privacy.**
   * Camera frames and audio never leave the device. Only landmarks reach the local backend.
   * Ask for consent before attaching landmarks to feedback (`consent_training`) and before using corrections for adaptation (`consent_adaptation`).
   * External upload (Adaption Labs) needs both the profile consent and a per-action confirmation.
   * Expose `POST /api/privacy/delete`, with a confirmation dialog.
8. **Resource hygiene.** Use only one camera owner at a time. Stop the camera when leaving the page, when the socket is superseded, or on permission errors. Release the microphone after every recording.
9. **Accessibility.**
   * Large high-contrast captions for recognized text.
   * Keyboard access for confirm, undo, clear and speak.
   * Visual (not audio-only) feedback for every state.
   * `aria-live="polite"` for new tokens.
   * Respect `prefers-reduced-motion` in playback transitions.

## 4. Recording UX (Training Studio)

* Recording only works for `usable` vocabulary entries and the reserved `_NONE` class. Everything else returns 422 `SIGN_NOT_VALIDATED`.
* The scaffold uses a 3 s countdown, then records 1.0 s for static signs and 2.5 s for dynamic ones. The backend accepts 3–300 frames, needs hands in at least 50% of frames, and rejects anything else with `INVALID_SAMPLE`.
* Show per-label counts, signer counts and `readiness.reasons` from `/api/datasets/statistics`. Warn when there are fewer than 3 signers, because the metrics will not be signer-independent.
* Sample review: `GET /api/datasets/samples/{id}` returns the frames, which can be drawn as skeleton playback. Offer delete.
* Training: poll `/api/training/status`, chart `progress.history` (loss/accuracy), then show `/api/evaluation/metrics?model_id=` (confusion matrix, per-class F1, latency, comparison with the deployed model). Deployment is a separate, explicit button.

## 5. Known scaffold limitations

* The scaffold UI is unstyled and has no routing library, i18n or tests.
* It was type-checked and built (`npm run build`), and the dev proxy, WebSocket and local MediaPipe assets were smoke-tested over HTTP. Live webcam extraction was **not** exercised in an automated browser. Do the handedness check in the Training Studio ("raise your right hand").

## 6. ISL alphabet & number model (backend change, 2026-12-20)

A real model is now deployed: `static-v001-isl-alnum-mlp-20261219-210714`. It recognises **35 static
hand-shapes, `FS_A`…`FS_Z` and `NUM_1`…`NUM_9`**, trained on a single-signer image dataset. See
`docs/reports/isl_images/REPORT.md` for measured results and limitations. No frontend file was changed
by this work. The items below are suggestions for the UI owner, and all of them are backward-compatible.

1. **Camera aspect.** Connect with `/ws/recognition?user_id=local&aspect=${video.videoWidth / video.videoHeight}`,
   or send `{"type":"configure","camera_aspect": w/h}` once the video metadata loads. If the UI sends nothing, the
   backend assumes 4/3, which is correct only for the current 640×480 camera request. A wrong aspect
   distorts hand geometry and lowers accuracy on portrait or 16:9 cameras.
2. **Space button.** Send `{"type":"buffer","op":"space"}` to separate spelled words. Existing undo, clear,
   confirm, dismiss and speak work unchanged.
3. **Render `BufferToken.display`.** Letters and digits show as single characters (`A`, `4`); `_SPACE`
   is `" "`. `buffer.text_preview` already joins them (`ANU 42`). Speak `literal_text` or `text` from
   `gloss-to-text` as before.
4. **Honest states.** `unknown` predictions carry reasons such as "two-handed sign but only one hand is
   visible" or "hand shape unlike any trained sign". Show them as a hint like "Sign not recognized", never
   as a letter.
5. **Hold-to-confirm.** A letter is emitted after a steady hold (`SIGNOVA_STATIC_HOLD_FRAMES`, plus an optional
   `SIGNOVA_STATIC_HOLD_MS`). `status.state == "holding"` can drive a progress ring.
6. **Scope text.** Say "fingerspelling (A–Z) and numbers (1–9)". Do not imply that sentence-level ISL is
   recognised.

## 7. Training Studio: image-dataset import and evaluation (2026-12-20)

Antigravity's UI is merged into `master`. This change was requested directly, as Training Studio work, and
was made **additively**: no existing component, style or behaviour was removed. Dynamic GRU and recorded-sample
training work as before.

* **New components:**
  * `src/components/ImageDatasetImport.tsx` is the "Bulk Image Dataset Import" panel. It provides the path form,
    polls progress, and shows a per-dataset report (sign mapping, hands detected, split, leakage check,
    warnings, rejected/flagged images).
  * `src/components/EvaluationReport.tsx` shows held-out accuracy, macro precision/recall/F1, live
    accept/reject rates, a confusion-matrix heatmap and a per-sign table. Its "Rejection & generalisation
    checks" section (`RobustnessNotes`) adds: one hand of a two-handed sign wrongly accepted, mirrored-hand
    accuracy and gate acceptance, other-source accuracy and wrong accepts (external_dev half), recorded
    signers ("not measured" until samples exist) and sign-convention conflict notes.
* **`TrainingStudio.tsx`:**
  * a *Training Data* select (recorded samples / imported image dataset), an image-dataset select, and an
    *Early-Stop Patience* input
  * readiness reasons shown for the chosen source
  * validation P/R/F1 shown on the last epoch
  * `<EvaluationReport>` shown after a successful job
* **`lib/api.ts` / `lib/types.ts`:**
  * `imageDatasets`, `imageDataset`, `importImageDataset`, `imageDatasetRejected`, `cancelImageImport`,
    `deleteImageDataset`
  * the `TrainingStartRequest` fields `source`, `image_dataset`, `patience`
  * the `ModelVersion` fields `source`, `image_dataset`
  * new `EvaluationMetrics` fields
* **API:** see `docs/API_CONTRACT.md` §3.4.1 and the 0.3.1 changelog entry. All changes are backward-compatible.
  A static model may now list `_NONE` as its last label (one hand of a two-handed sign): never show it as a sign.
* **Status:** type-checked and built (`npm run build`, vitest 6/6). **Not visually checked in a browser yet.**
  Restyle freely, but keep the honest states: show "not tested" when a sign has no test images, show
  external-set and leakage warnings, and never display accuracy without its warnings.

## 8. Sign to Voice: automatic speech (2026-12-20)

Adapted from the *idea* of the open-source "Sign-To-Speech-Conversion" project (recognise → build
the text → speak it); none of its code or its ASL model is used. SIGNOVA keeps its own ISL models
and speaks offline through the browser.

* **What the user sees:** a **Speak automatically** checkbox (default on, saved in preferences as
  `autoSpeak`) and a **Space** button next to Undo/Clear. Recognised signs are spoken without pressing
  anything; a "Spoken: …" line shows the last utterances.
* **Wiring (`SignToVoice.tsx`):** the socket is opened with `params: { speak: "1" }`. Each
  `{type:"speak"}` message is played **once per `utterance_id`** with `enqueueSpeech()` (queued, never
  cancels the previous word) and only while the checkbox is on. Turning it off calls `stopSpeaking()`.
* **What gets spoken is decided by the backend** (`backend/app/services/recognition/speech.py`), so the
  UI must not add its own speech triggers: word signs with a vocabulary `speech` text (HELLO →
  "Hello", THANK_YOU → "Thank you", NEED_WATER → "I need water") are spoken once when recognised;
  fingerspelled letters/numbers are spoken as one word when the hands are lowered, **Space** is
  pressed, or a word sign follows; uncertain candidates only after the user confirms them; typed
  tokens never. Lowering the hands after a spelled word also adds an automatic word break
  (`BufferToken.source: "auto"`), so the text shows the same words that were spoken.
* **API:** `docs/API_CONTRACT.md` §4 and the 0.4.0 changelog entry. Backward-compatible: clients that do
  not send `speak=1` never receive `speak` messages.
* **Status:** type-checked, built, vitest 6/6 and backend tests pass. **Not checked in a real browser
  with a webcam yet.**
