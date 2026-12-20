# SIGNOVA API Contract (v0.2.0)

This is the frontend integration contract. The backend implements it in `backend/app/api/*` with
schemas in `backend/app/schemas/*`. The frontend mirrors these in `frontend/src/lib/types.ts`.
The machine-readable spec is `docs/openapi.json` (regenerate with `python scripts/export_openapi.py`).
When the backend is running, interactive docs are at `http://127.0.0.1:8000/docs`.

**Stability rule:** fields may be *added* in later versions. Existing fields, endpoints and message
types are not renamed or removed without a version bump and an entry in the changelog at the end.

---

## 1. Conventions

| Topic | Rule |
|---|---|
| Base URL | Dev: same origin through the Vite proxy (`/api`, `/ws`, `/media`). Direct: `http://127.0.0.1:8000`. |
| Format | JSON (`application/json`) unless noted (multipart uploads, `audio/wav`). UTF-8, so Tamil text is plain JSON strings. |
| Auth | None. SIGNOVA is a single-machine, offline-first app bound to `127.0.0.1`. User separation uses a local `user_id` (default `"local"`). |
| CORS | `SIGNOVA_CORS_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`). |
| Timestamps | ISO-8601 UTC strings in REST. WebSocket `created_at` is UNIX seconds (float). Landmark `t` is client milliseconds. |
| Glosses | `UPPER_SNAKE_CASE`, e.g. `THANK_YOU`. `_NONE` is reserved for "no sign / resting hands" and is never emitted as a token. |
| Languages | `"en"` (English) and `"ta"` (Tamil). |

### 1.1 Error envelope (all non-2xx responses)

```json
{ "error": { "code": "DATASET_NOT_READY", "message": "human-readable text", "details": {} } }
```

| HTTP | Typical codes |
|---|---|
| 400 | `BAD_REQUEST`, `INVALID_AUDIO`, `UNSUPPORTED_MEDIA`, `UNKNOWN_GLOSS`, `CONFIRMATION_REQUIRED`, `DEPLOY_FAILED`, `ROLLBACK_FAILED`, `DATASET_ERROR`, `UNSUPPORTED_LANGUAGE`, `NO_HELDOUT` |
| 403 | `CONSENT_REQUIRED` |
| 404 | `NOT_FOUND`, `MODEL_UNTRAINED` (details include `setup_steps`) |
| 409 | `CONFLICT`, `TRAINING_IN_PROGRESS`, `DUPLICATE` |
| 413 | `PAYLOAD_TOO_LARGE` |
| 422 | `VALIDATION_ERROR` (details = list of `{loc, msg, type}`), `SIGN_NOT_VALIDATED`, `INVALID_SAMPLE`, `DATASET_NOT_READY` (details = readiness) |
| 503 | `SERVICE_UNAVAILABLE`, `ASR_UNAVAILABLE`, `TTS_DISABLED`, `TTS_UNAVAILABLE`, `TTS_FAILED`, `ADAPTION_NOT_CONFIGURED`, `ADAPTION_ERROR` |
| 500 | `INTERNAL_ERROR` |

The frontend `ApiError` class (`frontend/src/lib/api.ts`) also uses `status=0` with
`NETWORK_ERROR` / `TIMEOUT` when the backend is unreachable.

### 1.2 Honest "untrained" states

The backend never fabricates models, metrics or translations. If something is missing, it
reports so and returns `setup_steps`:

* `GET /api/system/status`: each component has `state` (`ready | degraded | unavailable | disabled | untrained | not_configured | error`) and `setup_steps`.
* `GET /api/models`: each kind is `deployed | untrained | load_error`, with `setup_steps`.
* Recognition returns `status: "model_unavailable"` and never guesses.
* The UI **must** show these states. It must not hide them or substitute demo data.

---

## 2. Landmark frame (shared by REST and WebSocket)

Produced in the browser by MediaPipe (`frontend/src/lib/landmarks.ts`). **Camera images are never sent.**

```json
{
  "t": 1712.5,
  "left_hand":  [[x, y, z], ... 21] | null,
  "right_hand": [[x, y, z], ... 21] | null,
  "pose": [[x, y, z, visibility], ... 33] | null,
  "face": [[x, y, z], ... 17] | null
}
```

* Coordinates are MediaPipe normalized image coordinates of the **unmirrored** camera image
  (x, y in 0..1, origin top-left). Mirror only the on-screen `<video>` with CSS (`-scale-x-100`).
* `left_hand` / `right_hand` are the **signer's anatomical** hands. `LandmarkExtractor` resolves
  this from pose wrists (pose index 15 = signer's left wrist, 16 = right). Without pose, it swaps
  MediaPipe's handedness label, because that label assumes a mirrored image.
* `face` is the 17-point `FACE_SUBSET` (indices `[1,152,10,33,133,362,263,61,291,13,14,70,105,300,334,234,454]`).
  The full 468- or 478-point mesh is also accepted and reduced server-side.
* Pose may also be sent as `[x,y,z]` (visibility defaults to 1).
* Invalid parts (wrong point count, NaN, far out of range) are treated as **missing**, not as errors.
* `t` must increase monotonically within a session.

---

## 3. REST endpoints

### 3.1 System

| Method | Path | Response |
|---|---|---|
| GET | `/api/health` | `HealthResponse {status:"ok", app, version, time}` |
| GET | `/api/system/status` | `SystemStatusResponse {version, env, hardware{platform, python, torch_installed, torch_version, cuda_available, cuda_device, onnxruntime_providers[]}, components{vocabulary, static_model, dynamic_model, dataset, llm, speech, sign_assets, adaptation, recognition_sessions}: ComponentStatus, limitations[]}` |

`ComponentStatus = {name, state, detail, meta{}, setup_steps[]}`. The first call can take a few
seconds because it probes torch/CUDA once and caches the result. After that it is fast. The Ollama
probe has a 3 s timeout and is cached for 15 s.

### 3.2 Vocabulary (validation-gated)

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/vocabulary` | | `VocabularyResponse {name, sign_language:"ISL", version, notice, strict_mode, summary{total, validated, unvalidated, rejected, usable, strict_mode}, entries: VocabularyEntry[]}` |
| POST | `/api/vocabulary` | `AddSignRequest {gloss, english, tamil?, english_synonyms[], tamil_synonyms[], category?}` | `201 VocabularyEntry` (starts `unvalidated`) |
| POST | `/api/vocabulary/{gloss}/validation` | `ValidateSignRequest {status: validated\|unvalidated\|rejected, validated_by, reference, notes?, motion?: static\|dynamic, hands?: one\|two, uses_face?}` | `VocabularyEntry`. `validated` **requires** `validated_by` + `reference` (422 otherwise). |

`VocabularyEntry = {gloss, english, tamil, english_synonyms[], tamil_synonyms[], category, motion, hands, uses_face, validation{status, validated_by, reference, validated_at, notes}, usable, sample_count, validated_asset_count}`.

In strict mode (the default), only `usable: true` entries can be recorded, recognized, typed into the sentence buffer or rendered as signs.

### 3.3 Recognition and models

| Method | Path | Body / Query | Response |
|---|---|---|---|
| POST | `/api/recognition/predict` | `{frames: LandmarkFrame[1..300], kind: static\|dynamic\|auto, user_id?, camera_aspect?}` | `Prediction`. `camera_aspect` = camera width/height (default `SIGNOVA_CAMERA_ASPECT`, 4/3). |
| GET | `/api/models` | | `{static: ModelKindState, dynamic: ModelKindState, versions: ModelVersion[]}` |
| GET | `/api/models/{model_id}` | | `ModelVersion` |
| POST | `/api/models/{model_id}/deploy` | `{confirm: true, notes?}` | `ModelVersion` (status `deployed`; the previous model of that kind becomes `archived`) |
| POST | `/api/models/rollback/{kind}` | | `ModelVersion` (re-deploys the previously deployed model) |
| GET | `/api/evaluation/metrics?model_id=…` or `?kind=static` | | `EvaluationMetrics`. 404 `MODEL_UNTRAINED` if nothing is deployed. |

Comparison-only image models (registry kind `image`, e.g. the MobileNetV3 baseline) are **not** returned by these endpoints: the browser streams landmarks, never pixels, so they cannot be deployed. `/api/models/{id}` and `/api/evaluation/metrics?model_id=` return 404 for them.

```ts
Prediction = { status: "accepted"|"uncertain"|"unknown"|"no_hands"|"model_unavailable",
  gloss: string|null, confidence: number|null /* temperature-calibrated */, margin: number|null,
  alternatives: {gloss, probability}[], model_kind: "static"|"dynamic"|null, model_id, reason: string, latency_ms }
ModelKindState = { kind, state: "deployed"|"untrained"|"load_error", deployed: ModelVersion|null, detail, setup_steps[] }
ModelVersion = { id, kind, version, status: "candidate"|"deployed"|"archived"|"failed", created_at, dataset_version,
  labels[], feature_fingerprint, onnx_size_bytes, latency_ms_mean, temperature,
  metrics: {accuracy, macro_f1, macro_precision, macro_recall, signer_independent, test_samples}, deployed_at, notes }
EvaluationMetrics = { model_id, kind, dataset_version, generated_at, split{strategy, signer_independent, sizes, signers},
  metrics{accuracy, macro_precision, macro_recall, macro_f1, weighted_f1, ece_uncalibrated, ece_calibrated, temperature, ...},
  per_class: {label, precision, recall, f1, support}[], confusion_matrix: {labels[], matrix[][]},
  model_size_bytes, latency_ms: {mean, p50, p95, runs, provider}, comparison: object|null, warnings[] }
```

**Decision semantics:** `accepted` means p ≥ 0.85 and margin ≥ 0.20. `uncertain` means p ≥ 0.55
and requires the user to confirm. Anything lower is `unknown`. Thresholds are configurable, and each
user has a `threshold_offset`. Show `metrics.signer_independent === false` as "evaluated on the same
signers (optimistic)".

### 3.4 Datasets and training (Module 3)

| Method | Path | Body / Query | Response |
|---|---|---|---|
| POST | `/api/datasets/samples` | `SampleCreateRequest {label, kind: static\|dynamic, signer_id /^[A-Za-z0-9_.-]+$/, frames[3..300], dominant_hand?, session_id?, notes?}` | `201 Sample`. 422 `SIGN_NOT_VALIDATED` / `INVALID_SAMPLE` (too few frames, hands visible in under 50% of frames). |
| GET | `/api/datasets/samples?label&kind&signer_id&limit&offset` | | `{samples: Sample[], total}` (newest first) |
| GET | `/api/datasets/samples/{id}` | | `{sample: Sample, frames: LandmarkFrame[]}` for review and visualization |
| DELETE | `/api/datasets/samples/{id}` | | `{ok, message}` |
| GET | `/api/datasets/statistics?min_samples_per_class=10` | | `DatasetStatistics {total_samples, by_kind, signers[], labels{GLOSS:{static, dynamic, total, signers[]}}, imbalance_ratio, versions[], readiness{static, dynamic: {ready, trainable_labels[], reasons[]}}, warnings[], min_samples_per_class}` |
| GET | `/api/datasets/versions` | | `DatasetVersion[] {version:"v0001", created_at, note, n_samples, label_counts}` |
| POST | `/api/datasets/versions` | `{note?, labels?}` | `201 DatasetVersion` (immutable snapshot) |
| POST | `/api/training/start` | `TrainingStartRequest {kind, dataset_version: "new"\|"latest"\|"vNNNN" = "new", epochs=60, seed=42, learning_rate=1e-3, batch_size=64, augment=true, augment_copies=4, min_samples_per_class=10, device: cpu\|cuda\|auto}` | `202 TrainingJob`. 422 `DATASET_NOT_READY`, 409 `TRAINING_IN_PROGRESS`. |
| GET | `/api/training/status` | | `{active: TrainingJob\|null, recent: TrainingJob[]}`. Poll every 1–2 s while `active`. |
| GET | `/api/training/jobs/{id}` | | `TrainingJob` |
| POST | `/api/training/cancel` | | `TrainingJob` (status `cancelled`) |

```ts
TrainingJob = { id, kind, dataset_version, status: "queued"|"running"|"succeeded"|"failed"|"cancelled", params, created_at,
  finished_at, model_id, error,
  progress: { phase: "loading"|"training"|"calibrating"|"evaluating"|"exporting"|"done"|"failed", epoch, epochs, message,
              history: {epoch, train_loss, val_loss, train_accuracy, val_accuracy}[], best_val_accuracy },
  log_tail: string[] }
```

A successful job registers a **candidate**. It is never deployed automatically. Show its
evaluation, including the comparison with the currently deployed model, then let the user call
`deploy`.

### 3.5 Translation (Modules 2 and 4)

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/api/translation/gloss-to-text` | `{glosses: string[1..64], target_language: en\|ta = en, use_llm = true}` | `GlossToTextResponse` |
| POST | `/api/translation/text-to-gloss` | `{text (1..500 chars), source_language: en\|ta = en, use_llm = false}` | `TextToGlossResponse` |

```ts
GlossToTextResponse = { confirmed_glosses: string[] /* never modified */, text, literal_text /* always available */,
  target_language, method: "llm"|"rule_based", is_inferred: boolean, llm_model, confidence: "high"|"medium"|"low"|null,
  notes, warnings: string[], latency_ms }
TextToGlossResponse = { text, source_language, method, gloss_sequence: string[], tokens: GlossToken[],
  unsupported_words: string[], warnings: string[], playback: PlaybackPlan, latency_ms }
GlossToken = { source_text, gloss|null, kind: "sign"|"fingerspell"|"text_fallback",
  matched_by: "exact"|"synonym"|"lemma"|"phrase"|"llm"|null, has_validated_asset }
PlaybackPlan = { items: PlaybackItem[], total_duration_ms, has_fallbacks }
PlaybackItem = { index, kind: "sign"|"fingerspell_letter"|"text_fallback", gloss, label, source_text, asset_id,
  asset_url /* backend-relative, e.g. /media/signs/... */, asset_type: "video"|"animation"|"image"|null,
  duration_ms, attribution, license, notice /* show it when non-null */ }
```

UI requirements:
* When `is_inferred` is true, label the sentence as an AI suggestion and keep `confirmed_glosses` / `literal_text` visible.
* `text_fallback` items are **not signs**. Show the `notice`.
* When the LLM is unavailable or its output fails validation, `method` is `rule_based` and `warnings` explains why. This is normal, not an error.

### 3.6 Speech

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/api/speech/transcribe` | multipart: `file` (webm/ogg/wav/mp3/m4a, ≤10 MB, 0.3–60 s), `language` = `en`\|`ta`\|`auto` | `TranscriptionResponse {text, language, language_probability, duration_s, segments[{start, end, text}], model, device, warnings[], latency_ms}` |
| POST | `/api/speech/synthesize` | `{text, language}` | `audio/wav`, or 503 `TTS_DISABLED` (default). Use browser `speechSynthesis` first. |

The first transcription loads the Whisper model (and downloads it once), which can take 10–60 s,
so use a timeout of at least 300 s. Silent audio returns `text: ""` with a warning, not an error.

### 3.7 Sign assets

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/sign-assets?gloss&status` | | `{assets: SignAsset[], total, fingerspelling_available}` |
| POST | `/api/sign-assets` | multipart: `file` (.mp4 .webm .gif .webp .png .jpg, ≤50 MB), `gloss`, `source`, `license`, `attribution?`, `duration_ms?`, `notes?` | `201 SignAsset` (`pending`) |
| POST | `/api/sign-assets/{id}/validation` | `{status: validated\|rejected\|pending, validated_by, notes?}` | `SignAsset` |
| DELETE | `/api/sign-assets/{id}` | | `{ok}` |
| POST | `/api/sign-assets/sync` | | `{synced, skipped, errors[]}` (re-reads `assets/signs/manifest.json`) |

`SignAsset = {id, gloss, sign_language, asset_type, url, source, license, attribution, duration_ms, validation_status, validated_by, validated_at, notes}`.
Media is served from `GET /media/signs/<path>`. Fingerspelling letters use the glosses `FS_A` … `FS_Z`.

### 3.8 Personalization and feedback (Module 6)

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/users/{id}` | | `UserProfile` (created on first access) |
| PUT | `/api/users/{id}` | `UserProfileUpdate` (all fields optional) | `UserProfile` |
| POST | `/api/users/{id}/calibration` | `{frames: LandmarkFrame[10..300]}` (2–5 s of hands resting in the lap) | `{user_id, calibration{rest_zone_y, shoulder_width, shoulder_y, frames, warning?}}` |
| POST | `/api/feedback` | `FeedbackCreate {user_id="local", kind: gesture_label\|language, predicted?, corrected, context?, frames?, sample_kind?, consent_training=false, consent_adaptation=false}` | `201 FeedbackItem` (+ `warnings[]`) |
| GET | `/api/feedback?status&kind&limit` | | `{items: FeedbackItem[], total}` |
| POST | `/api/feedback/{id}/review` | `{decision: approve\|reject, note?, label_override?, signer_id?}` | `FeedbackItem` |

```ts
UserProfile = { id, display_name, dominant_hand: "right"|"left", preferred_language, threshold_offset /* -0.2..0.2 */,
  favorite_glosses[], hidden_glosses[], calibration, consent_store_corrections, consent_training_samples,
  consent_adaptation_examples, consent_external_upload /* all default false */ }
```

* Landmarks attached to feedback are stored only when `consent_training=true`. Otherwise they are discarded, with a warning.
* Approving a `gesture_label` item adds a dataset sample (`source="correction"`). Approving a `language` item with `consent_adaptation` and `context.glosses` adds a language example.
* Nothing retrains or deploys automatically.

### 3.9 Adaptation (Module 5)

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/adaptation/status` | | `{provider, state: disabled\|not_configured\|sdk_missing\|ready\|error, message, sdk_installed, sdk_version, setup_steps[], capabilities[{name, supported, sdk_method, notes}], examples{total, train, heldout, consented_corrections, curated}, jobs[]}` |
| POST | `/api/adaptation/examples` | `{gloss_sequence[], target_language, text, split: train\|heldout}` | `201 {id, split, content_hash}`. 409 `DUPLICATE`. |
| GET | `/api/adaptation/examples?split` | | `{examples[], counts}` |
| POST | `/api/adaptation/datasets/export` | | `{train_file, heldout_file, train, heldout, rejected[], note}` (local only) |
| POST | `/api/adaptation/datasets/upload?user_id=local` | `{confirm_external_upload: true, run_adapt=false, estimate_only=true, deduplication=true, prompt_rephrase=false}` | `AdaptationJob`. 403 `CONSENT_REQUIRED`, 503 `ADAPTION_NOT_CONFIGURED`. |
| POST | `/api/adaptation/jobs/{id}/refresh` | | `AdaptationJob` |
| POST | `/api/adaptation/evaluate` | `{base_model, adapted_model?, target_language, max_examples}` | `{language, heldout_examples, base{model, semantic_preservation, unsupported_token_rate, chrf, exact_match, latency_ms, evaluated, failures}, adapted{…}}` |

### 3.10 Privacy

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/privacy/summary` | | `{stores_camera_frames: false, stores_audio: false, data_locations{}, counts{}, external_services{}}` |
| POST | `/api/privacy/delete` | `{scope: all\|samples\|feedback\|profiles\|language_examples\|adaptation_jobs\|models, user_id?, confirm: "DELETE"}` | `{deleted: {…counts}}` |

---

## 4. WebSocket `/ws/recognition?user_id=local&aspect=1.3333`

`aspect` (optional, 0.2–5) is the camera **width / height** of the unmirrored video the landmarks come from (`video.videoWidth / video.videoHeight`). MediaPipe normalises x and y separately, so the hands-reference features need it to recover true geometry. Default: `SIGNOVA_CAMERA_ASPECT` (4/3, i.e. 640×480). An out-of-range value closes the socket with **4400**. It can also be changed later with `configure`.

One JSON object per message, in both directions. Use `RecognitionSocket` (`frontend/src/lib/recognitionSocket.ts`).

### 4.1 Lifecycle and reliability

1. Connect. The server sends `session`, then `notice{code:"MODEL_UNTRAINED"}` if no model is deployed. Hand tracking status still works without a model.
2. Stream `frame` messages at up to 30 fps. Frames go through a **bounded queue** (default 8). When it is full, the **oldest** frame is dropped and counted in `status.frames_dropped`. The client should also skip frames while `ws.bufferedAmount` is high (`sendFrame` does this).
3. **Single session:** a new connection closes the previous one with code **4001** ("superseded"). Do not auto-reconnect after a 4001.
4. Close codes: `1000` normal, `4001` superseded, `4400` invalid `user_id` or `aspect`. On other abnormal closes, reconnect with backoff (built into `RecognitionSocket`).
5. Messages larger than 64 KB are rejected with `error{PAYLOAD_TOO_LARGE}`.
6. Stop the camera when the socket closes or the page changes (`useLandmarkStream` releases it on unmount).

### 4.2 Client → server

| type | fields | effect |
|---|---|---|
| `frame` | `frame: LandmarkFrame` | queued for recognition |
| `confirm` | `candidate_id, gloss?` | confirms an uncertain candidate. A `gloss` different from the prediction counts as a correction. |
| `dismiss` | `candidate_id` | discards the candidate |
| `buffer` | `op: undo\|clear` | edit the sentence buffer |
| `buffer` | `op: space` | word break between fingerspelled letters/digits (`_SPACE` token). Ignored on an empty buffer or after another space. |
| `buffer` | `op: delete, token_id` | |
| `buffer` | `op: replace, token_id, gloss` | gloss must be usable |
| `buffer` | `op: insert, index, gloss` / `op: append, gloss` | typed tokens (`source:"typed"`) |
| `configure` | `camera_aspect: number (0.2–5)` | updates the camera aspect for this session; server replies `configured{camera_aspect}` (or `error{INVALID_REQUEST}`) |
| `reset` | | resets segmentation state |
| `get_state` | | server replies with `session` |
| `ping` | `t?` | server replies `pong{t}` |

### 4.3 Server → client

| type | fields |
|---|---|
| `session` | `session_id, user_id, models{static, dynamic: {state, model_id?, labels?}}, buffer: BufferSnapshot, candidates: Candidate[]` |
| `status` | `status: {state: no_hands\|tracking\|holding\|moving\|resting, hands: ("left"\|"right")[], fps, frames_received, frames_dropped, inference_count, models}`. Sent on state change and at most every 250 ms. |
| `prediction` | `prediction: Prediction`, plus `token_id` when `accepted` (already appended to the buffer), or `candidate: Candidate` when `uncertain` |
| `buffer` | `buffer: BufferSnapshot {tokens: BufferToken[], text_preview, can_undo}` |
| `candidates` | `candidates: Candidate[]` (current pending list) |
| `correction_recorded_locally` | `predicted, corrected, token_id, hint`. The UI may offer to submit `POST /api/feedback` (with explicit consent). |
| `notice` | `code, message` |
| `error` | `code: INVALID_JSON\|INVALID_FRAME\|PAYLOAD_TOO_LARGE\|UNKNOWN_MESSAGE\|NOT_FOUND\|INVALID_REQUEST\|PROCESSING_ERROR, message` |
| `configured` | `camera_aspect` |
| `pong` | `t` |
| `closing` | `code, reason` (sent just before a server-side close) |

`BufferToken = {id, gloss, source: recognized|confirmed|corrected|typed, confidence, created_at, kind: sign|letter|digit|space, display}`.
`display` is the character for letter/digit tokens (`FS_A` → `A`, `NUM_4` → `4`), `" "` for `_SPACE`, and the gloss for word signs. `text_preview` joins consecutive letters/digits into words (`FS_A FS_N FS_U _SPACE NUM_4 NUM_2` → `ANU 42`).

**Alphabet & number glosses.** The deployed ISL image-dataset model recognises 35 static hand-shapes: `FS_A`…`FS_Z` and `NUM_1`…`NUM_9` (no `NUM_0`). They are ordinary glosses everywhere (vocabulary, buffer, `gloss-to-text`); `_SPACE` is accepted by `gloss-to-text` as a word separator, and spelled runs are rendered exactly (the LLM may not alter them). This is fingerspelling/number recognition, **not** general ISL sentence translation.
`Candidate = {id, status:"uncertain", gloss, confidence, alternatives[{gloss, probability}], model_kind, created_at}` (at most 5 pending).

**Status `state` guide for UI:** `no_hands` means show "Show your hands". `resting` means hands are in
the calibrated rest zone. `holding` means a still handshape, which triggers static recognition.
`moving` means a dynamic sign is in progress. A `prediction` with status `unknown` means "Sign not
recognized". It never adds a token.

Static predictions pass extra safety guards before a token is emitted (`reason` explains which one fired): `hand shape unlike any trained sign (distance … > …)` (Mahalanobis unknown-sign gate → `unknown`), `<GLOSS> is a two-handed sign but only one hand is visible` (→ `unknown`), and `prediction unstable during the hold (…% agreement)` (→ `uncertain`). Hold duration and agreement are set by `SIGNOVA_STATIC_HOLD_FRAMES`, `SIGNOVA_STATIC_HOLD_MS` and `SIGNOVA_MIN_AGREEMENT`; a sign is emitted only once per hold and repeats need the hand to change or `SIGNOVA_DUPLICATE_WINDOW_MS` to pass.

### 4.4 Typical flows

* **Sign → voice:** stream frames → `accepted` tokens appear in `buffer` → user resolves `candidates` → `POST /api/translation/gloss-to-text` with `buffer.tokens.map(t => t.gloss)` → speak `text` with `speechSynthesis` (the `speak()` helper).
* **Voice → sign:** record with `AudioRecorder` → `POST /api/speech/transcribe` → user can edit the text → `POST /api/translation/text-to-gloss` → play `playback.items` with prev/next/replay/speed controls.
* **Training:** `GET /api/vocabulary` (usable signs) → record with `useLandmarkStream` → `POST /api/datasets/samples` → `GET /api/datasets/statistics` (readiness) → `POST /api/training/start` → poll `/api/training/status` → `GET /api/evaluation/metrics?model_id=` → `POST /api/models/{id}/deploy`.

---

## 5. Changelog

* **0.1.0:** initial contract.
* **0.2.0:** ISL alphabet/number model: `FS_*`/`NUM_*` glosses, `_SPACE`, buffer `op: space`, `BufferToken.kind/display`, WS `?aspect=` + `configure`/`configured`, `PredictRequest.camera_aspect`, static safety-guard reasons, image models hidden from model endpoints.
