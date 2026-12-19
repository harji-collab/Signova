# SIGNOVA Privacy and Data Handling

SIGNOVA is **local-first**. Sign recognition, speech recognition, language processing and training all run on your own computer. Nothing is sent to a remote service unless you configure it and explicitly request it (only the optional Adaption Labs integration does this).

## What is and is not stored

| Data | Stored? | Where | Notes |
|---|---|---|---|
| Camera video / images | **Never** | — | MediaPipe runs in the browser. Only landmark coordinates are sent to the local backend. The offline collector also saves landmarks only. |
| Live recognition landmarks | **No** (memory only) | — | Held in bounded in-memory buffers for the active session and discarded on disconnect. |
| Recorded training samples (landmarks) | Yes, when you record them | `ml/datasets/local/` | Biometric-adjacent data (hand/body/face geometry). Git-ignored. Linked to a *pseudonymous* signer id (e.g. `s01`). |
| Microphone audio | **No** | — | Uploaded audio is decoded in memory, transcribed, and discarded. Only the text is returned. |
| Backend TTS audio (optional SAPI) | Temporary only | OS temp dir | Deleted right after synthesis. |
| Corrections / feedback | Yes, when you submit them | `data/signova.db`, `data/feedback/` | Landmarks attached to a gesture correction are kept **only if `consent_training` is true**. Otherwise they are discarded and a warning says so. |
| Language examples (gloss → sentence) | Yes, consented only | `data/signova.db` | Used for local evaluation and optional adaptation. |
| User profile (preferences, calibration, consents) | Yes | `data/signova.db` | No real name required. All consents default to **off**. |
| Trained models | Yes | `ml/models/runs/`, `ml/models/registry.json` | Derived from your samples. Git-ignored. |
| Adaption export files | Only when you export | `data/adaption_exports/` | Git-ignored. |
| Downloaded model weights | Yes | `data/whisper/`, `frontend/public/mediapipe/` | Public model files, not personal data. |

`GET /api/privacy/summary` reports these locations and the current item counts.

## Consents (all default OFF)

What the **server enforces**:

| Flag | Where | Effect |
|---|---|---|
| `consent_training` | each feedback item | Landmarks attached to a gesture correction are stored only if this is true. Approving the item turns them into a training sample. |
| `consent_adaptation` | each feedback item | Only then does an approved language correction become a gloss→sentence example. |
| `consent_external_upload` | user profile | Required (HTTP 403 `CONSENT_REQUIRED` otherwise) before anything is uploaded to Adaption Labs, in addition to an API key and an explicit request. |

The profile flags `consent_store_corrections`, `consent_training_samples` and `consent_adaptation_examples` are **stored preferences**. The UI uses them to pre-fill and remember the per-item choices above, but they do not on their own permit anything server-side.

Nothing is retrained, deployed or uploaded automatically. Corrections go to a review queue, and a person approves or rejects each one.

## Network connections

| Component | When it connects | To where |
|---|---|---|
| Ollama | Only if enabled | `http://127.0.0.1:11434` (local) |
| Faster-Whisper | Once, to download model weights | Hugging Face. After that it works offline. |
| MediaPipe | Once, during setup (`scripts/download_assets.py`) | Google storage. Afterwards it is served locally. |
| Adaption Labs | Only if enabled **and** configured **and** consented **and** explicitly requested | `api.prod.adaptionlabs.ai` (sends language examples only: gloss sequences + sentences, never landmarks; the held-out set is never uploaded) |

The backend binds to `127.0.0.1` by default. Change `SIGNOVA_HOST` only if you understand the exposure. The API has no authentication because it is designed for a single local user.

## Deleting data

`POST /api/privacy/delete` with `{"scope": ..., "confirm": "DELETE"}`, optionally with `"user_id"` to limit deletion to one signer or user:

| Scope | Deletes |
|---|---|
| `samples` | Landmark samples (all, or one signer's) |
| `feedback` | Feedback items and their stored landmarks |
| `language_examples` | Language examples |
| `adaptation_jobs` | Local adaptation job records (remote provider data must be deleted with the provider) |
| `profiles` | User profiles (a fresh default `local` profile is recreated) |
| `models` | All trained models and the registry |
| `all` | Everything above, plus dataset version manifests and the Adaption export folder |

From the command line: `python -m ml.datasets.dataset_cli delete <sample_id>`. Or delete the folders listed above while the backend is stopped.

Deleting samples does **not** remove the influence of that data from already-trained models. Delete or retrain the models too (`scope: "models"`, or retrain on a new dataset version).

## Recommendations

* Get informed consent from every person you record, and tell them how to have their samples deleted.
* Use pseudonymous signer ids. Keep any mapping to real people outside SIGNOVA.
* Do not commit `ml/datasets/local/`, `data/` or `.env`. The `.gitignore` already excludes them. Check before sharing the repository.
* Only add sign videos you own or are licensed to use, and record their source and license in the asset manifest.
