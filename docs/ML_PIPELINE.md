# SIGNOVA ML Pipeline

This guide takes you from an empty project to a deployed, evaluated sign classifier. It assumes no prior ML experience. All commands run from the repo root in PowerShell, using the project virtual environment:

```powershell
.venv\Scripts\Activate.ps1          # or prefix commands with .venv\Scripts\python
```

> SIGNOVA ships with **no dataset and no trained model**. Every number you see in the app comes from data you recorded and a model you trained.

---

## 0. Concepts in one minute

| Term | Meaning here |
|---|---|
| **Gloss** | An uppercase label for a sign, e.g. `HELLO`, `THANK_YOU`. |
| **Static sign** | Identified by hand shape/position while the hands are still (e.g. many letters/numbers). Classified by an **MLP** (a small feed-forward network). |
| **Dynamic sign** | Identified by movement over time. Classified by a **GRU** (a recurrent network that reads a sequence). |
| **Landmarks** | 3-D keypoints from MediaPipe: 21 per hand, 33 pose, 17 selected face points. SIGNOVA never stores video. |
| **Signer-independent** | The test set contains only people the model never saw in training. This is the only honest estimate of how it works for a *new* user. |
| **Calibration** | Adjusting confidence scores (temperature scaling) so "0.9" really means about 90 % correct. This is what makes the accept/reject thresholds meaningful. |
| **`_NONE`** | An optional class of "not a sign" recordings (resting hands, scratching, fidgeting). It improves rejection of unknown gestures. |

---

## 1. Validate the vocabulary (required)

`ml/datasets/vocabulary.json` lists 28 **candidate** glosses with English and Tamil meanings. They are all `unvalidated`. SIGNOVA does not claim to know the correct ISL form of any sign. ISL also varies by region. Before recording, confirm each sign with a qualified ISL signer or an authoritative reference such as the ISLRTC ISL dictionary, and decide whether it is `static` or `dynamic`.

```powershell
python -m ml.datasets.dataset_cli validate HELLO --by "R. Kumar (ISL teacher)" --reference "ISLRTC dictionary entry HELLO" --motion dynamic
python -m ml.datasets.dataset_cli reject SORRY --by "R. Kumar" --notes "regional form differs; re-check"
```

You can do the same through the API (`POST /api/vocabulary/{gloss}/validation`) or in the Training Studio. Only validated signs can be recorded, trained, recognized or rendered (`SIGNOVA_STRICT_VOCABULARY=true`). Add new signs with `POST /api/vocabulary`.

---

## 2. Record landmark samples

**Target:** ≥ 10 samples per sign per person, from **≥ 3 different people** (more is better; 20–30 per person is comfortable). Vary the distance to the camera, the lighting, the clothing and the speed. Optionally record 20–40 `_NONE` samples per person.

### Option A: Training Studio (browser)
The frontend records with MediaPipe in the browser and posts frames to `POST /api/datasets/samples`.

### Option B: Offline collector (OpenCV + MediaPipe Python)
Requires `requirements-ml.txt` (mediapipe) and the `.task` models from `scripts\download_assets.py`.

```powershell
python -m ml.collection.collect --label HELLO --kind dynamic --signer s01 --count 20
python -m ml.collection.collect --label A --kind static --signer s02 --dominant-hand left
python -m ml.collection.collect --label _NONE --kind static --signer s01 --count 30
```

Keys: **SPACE** records one sample (3-2-1 countdown, then 1.0 s for static or 2.5 s for dynamic), **d** deletes the last sample from this session, **q/ESC** quits and releases the camera. Use pseudonymous signer ids (`s01`, `s02`…). The split logic needs them, but it never needs real names.

**Quality gates applied on save:** at least 3 frames (static) or 8 frames (dynamic), hands visible in ≥ 50 % of frames (not required for `_NONE`), well-formed landmark arrays, and a label that is validated.

### Inspect and clean

```powershell
python -m ml.datasets.dataset_cli stats                 # per-label / per-signer counts, imbalance
python -m ml.datasets.dataset_cli list --label HELLO
python -m ml.datasets.dataset_cli delete <sample_id>
```

Samples are stored in `ml/datasets/local/samples/` as `<id>.npz` (arrays) plus `<id>.json` (metadata). This folder is **biometric data**: it is git-ignored and deletable from the app (`POST /api/privacy/delete`).

---

## 3. Freeze a dataset version

A version is an immutable manifest of sample ids plus a sha256 of each file. Training on a version is reproducible, and changed or tampered files are detected when loaded.

```powershell
python -m ml.datasets.dataset_cli version --note "3 signers, session 2"
python -m ml.datasets.dataset_cli versions
```

The trainer's default `--dataset-version new` freezes the current samples automatically.

---

## 4. Features (shared by training and serving)

`ml/preprocessing/features.py` is the **only** feature implementation, used by both the trainer and the live engine.

Per frame (212 values):

* **Canonicalization:** coordinates are centred on the shoulders and scaled by shoulder width. When the signer is left-dominant, everything is mirrored so the dominant hand is always in the same slot.
* **Each hand slot (×2, 68 values):** presence flag; 21×3 hand shape relative to the wrist, scaled by hand size; wrist position relative to the shoulders; palm normal; relative hand size.
* **Pose (15), hand-to-face distances (6), face points (52), inter-hand relation (3).**

Missing hands or body parts become zeros plus a presence flag, never invented values.

* **Static input:** the mean of the last `static_window` (8) frames.
* **Dynamic input:** trimmed to the frames where hands are present, resampled to 32 steps, with hand-slot velocities appended (348 values per step).

Every model records the `FeatureConfig` and its fingerprint in `metadata.json`. A model whose fingerprint does not match the running code is not compared or served.

To export feature arrays for your own experiments:
```powershell
python -m ml.preprocessing.preprocess --kind static --dataset-version latest --out data\features_static.npz
```

---

## 5. Splits and augmentation

* **Split** (`ml/preprocessing/splits.py`, seed 42, 70/15/15):
  * With ≥ 3 signers, whole signers are assigned to train, validation or test, so the split is **signer-independent**.
  * With fewer signers, the split is stratified by sample and the report is flagged `signer_independent: false`. Treat those metrics as optimistic.
* **Augmentation** (`ml/preprocessing/augment.py`, training split only, 4 copies by default): small rotation, scale, translation and landmark jitter; for dynamic signs, also time-warp, frame drop and occasional hand dropout. Validation and test data are never augmented.
* **Class balance:** class-weighted cross-entropy. `dataset_cli stats` warns about imbalance.
* A label needs at least `--min-per-class` samples (default 10) to be included. At least 2 real labels are required.

---

## 6. Train

```powershell
python -m ml.training.train_static              # MLP for static signs
python -m ml.training.train_dynamic             # GRU for dynamic signs
```

You can also click **Train** in the Training Studio (`POST /api/training/start`). That runs the same script as a background subprocess and streams progress.

| Option | Default | Notes |
|---|---|---|
| `--dataset-version` | `new` | `new`, `latest` or `vNNNN` |
| `--epochs` / `--patience` | 60 / 15 | early stopping on validation loss |
| `--lr` / `--batch-size` | 1e-3 / 64 | AdamW (weight decay 1e-4), cosine schedule |
| `--augment-copies` | 4 | 0 disables augmentation |
| `--min-per-class` | 10 | labels with fewer samples are skipped |
| `--seed` | 42 | split, augmentation, init and shuffling are all seeded |
| `--device` | `auto` | `cuda` if available, otherwise `cpu` |
| `--allow-unvalidated` | off | **development only**. Never deploy such a model. |
| `--no-register` | off | evaluate without adding to the registry |

Models:

* **StaticMLP:** input normalizer → 256 → 128 (LayerNorm, GELU, dropout) → classes.
* **DynamicGRU:** normalizer → 128 projection → 2-layer bidirectional GRU (128) → mean+max pooling → classes.

Both use label smoothing 0.05.

After training, the script:

1. Restores the best epoch.
2. Fits a **temperature** on the validation set (calibration).
3. Exports **ONNX** (opset 17) and checks that ONNX Runtime matches PyTorch to within 1e-3.
4. Evaluates on the held-out **test** set.
5. Benchmarks CPU latency.
6. Compares against the currently deployed model on shared labels.
7. Writes `ml/models/runs/<model_id>/{model.onnx, model.pt, metadata.json, evaluation.json}` and registers the model as a **candidate**. It does not deploy it.

Exit codes: `0` success, `2` not enough data (with a clear message), `1` error.

Typical CPU time with 20 signs × 3 signers × 20 samples is about 1 minute for the MLP and a few minutes for the GRU.

---

## 7. Evaluate, compare, deploy, roll back

`evaluation.json` contains:

* accuracy, macro precision, recall and F1
* per-class precision, recall and F1 plus support
* the confusion matrix
* expected calibration error before and after temperature scaling (`ece_uncalibrated`, `ece_calibrated`)
* latency (mean and p95 in ms) and model size
* split details, including `signer_independent`
* training history
* comparison with the deployed model
* warnings

```powershell
python -m ml.evaluation.evaluate --list
python -m ml.evaluation.evaluate --model-id static-v002-...                          # stored report
python -m ml.evaluation.evaluate --model-id static-v002-... --dataset-version v0004  # fresh evaluation
python -m ml.evaluation.evaluate --compare static-v001-... static-v002-... --dataset-version v0004
python -m ml.evaluation.evaluate --deploy static-v002-...
python -m ml.evaluation.evaluate --rollback static
```

A fresh evaluation reports how many of the evaluated samples the model was trained on. For an honest number, evaluate on a version containing **new signers' recordings**.

What to look for before deploying:

* **Macro-F1, not just accuracy.** Accuracy hides weak classes.
* **The confusion matrix.** Pairs of signs that get confused may need more varied recordings, or should not both be in the vocabulary.
* **`signer_independent: true`.**
* **Low `ece_calibrated`** (≈ < 0.05). Otherwise the accept/uncertain thresholds will not behave as configured.

Deploy explicitly, via the CLI, the Studio or `POST /api/models/{id}/deploy {"confirm": true}`. The running server picks up the newly deployed model within about a second, including deploys made from the CLI. The previous model stays available for `rollback`.

---

## 8. Tuning live recognition

These settings live in `.env` (see `.env.example`). Each user can also apply a personal `threshold_offset` and a calibrated rest zone (`POST /api/users/{id}/calibration`).

| Symptom | Try |
|---|---|
| Correct signs come back as "uncertain" too often | Record more varied samples, or lower `SIGNOVA_ACCEPT_THRESHOLD` slightly (e.g. 0.80) |
| Wrong signs get accepted | Raise `SIGNOVA_ACCEPT_THRESHOLD` / `SIGNOVA_MIN_MARGIN`; record `_NONE` |
| Static signs fire while still moving | Lower `SIGNOVA_STILL_SPEED` or raise `SIGNOVA_STATIC_HOLD_FRAMES` |
| Dynamic signs are cut short or merged | Adjust `SIGNOVA_MOVING_SPEED`, `SIGNOVA_END_HOLD_FRAMES` and `SIGNOVA_DYNAMIC_MAX_FRAMES`; pause briefly between signs |
| The same sign repeats | Raise `SIGNOVA_DUPLICATE_WINDOW_MS`; lower your hands between repeated signs |
| You always want manual confirmation | `SIGNOVA_REQUIRE_CONFIRMATION=true` |

Corrections made in the app go to a **review queue** (`/api/feedback`). Nothing is retrained or deployed automatically. Approved gesture corrections, together with consented landmarks, become new samples for your next manual training run.

---

## 9. GPU (optional)

Inference always uses ONNX Runtime on CPU, which is fast enough for these small models. A GPU only speeds up **training** and **Whisper**.

* **PyTorch training on the RTX 3050:** run `scripts\setup_windows.ps1 -Cuda`, or:
  ```powershell
  .venv\Scripts\python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  .venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
  ```
  The CUDA wheel bundles its own CUDA runtime and cuDNN. You only need a recent NVIDIA driver. Then train with `--device cuda`. If CUDA is unavailable, the trainer falls back to CPU and says so.
* **Faster-Whisper on GPU** (`SIGNOVA_WHISPER_DEVICE=cuda`, `SIGNOVA_WHISPER_COMPUTE_TYPE=float16`) needs the CUDA 12 cuBLAS and **cuDNN 9** DLLs on `PATH`, as ctranslate2 4.5 requires. See the faster-whisper README, "GPU" section, for Windows options. If loading on CUDA fails, SIGNOVA logs the error and falls back to CPU INT8.

*Status on the development machine:* GPU paths are implemented but have **not** been exercised (the CPU torch build is installed). CPU paths are tested.

---

## 9b. Image datasets (static signs from photos)

Use this when you have a folder of labelled **still images**, one sub-folder per sign. The images are
never copied or modified. A step-by-step guide with exact PowerShell commands (Training Studio, CLI and
REST) is in [IMAGE_DATASET_TRAINING.md](IMAGE_DATASET_TRAINING.md).

**Main route (any static-sign image dataset).** This route is a bulk import followed by training:

```powershell
.\.venv\Scripts\python -m ml.datasets.isl_images.importer --root "C:\path\to\dataset" --name "my signs"
.\.venv\Scripts\python -m ml.training.train_isl_landmarks --work "data\image_datasets\<dataset id>" --device cuda
```

The same jobs run from **Training Studio → Bulk Image Dataset Import** (`POST /api/datasets/images/import`),
followed by **Training Data: Imported image dataset** (`POST /api/training/start` with `source: "images"`).

| Stage | What it does |
|---|---|
| Discover | Each folder name becomes one sign. Folders are mapped to Sign Dictionary glosses by: explicit `--map` → `_NONE` → letter/digit (`FS_A`, `NUM_7`) → gloss id → English word/synonym. Unmatched folders are skipped and reported, or added as *unvalidated* entries with `--add-missing-signs`. |
| Validate | Decodes every image. Rejects corrupt or truncated files and images under 32 px, drops byte-identical duplicates, and rejects images filed under two different signs. Each reason is written to `rejected.csv`. |
| Extract | MediaPipe Hand Landmarker (IMAGE mode, ≤ 2 hands), run in parallel worker processes. Results are cached by MD5 + settings + model hash and reused across imports. Images with no hand, or with one hand for a two-handed sign, are *flagged*. They are excluded from training but counted in end-to-end accuracy. |
| Split | `signer_holdout` if every image has a signer (sub-folder `sign/signer/` or `signers.csv`) and there are ≥ 3 signers. Otherwise `frame_blocks` for video-frame file names. Otherwise `near_duplicate_groups` (dHash clusters never straddle splits). Leakage is measured against a random-split baseline. |
| Train | Only validated signs with ≥ `--min-per-class` complete training images are used. The 159-dim hands features are computed by the same `frame_features` code as live inference. Training uses an MLP, CUDA if available, early stopping on validation loss, per-epoch validation precision/recall/F1, temperature calibration and the Mahalanobis unknown-sign gate. Defaults since the external audit: realistic landmark augmentation (`--augment realistic`), a `_NONE` class learned from real one-hand views of two-handed signs (`--partial-negatives on`; a single hand that *is* a one-handed sign is left out), and a gate fitted on the same augmented, mirrored variation as the classifier (`--gate-fit augmented`). |
| Evaluate | Held-out test, live rule through the real engine (`predict_once`), one-hand views of two-handed signs, robustness to mirrored / tilted / side views, other-source images on their `external_dev` half only (with sign-convention conflict flags), and recorded Training Studio samples as a signer-independent check. |
| Audit | `python -m ml.evaluation.external_audit --work <dataset> --model-id <id> [--model-id <id2>]` checks label mapping, feature parity, ONNX parity, confusion, label permutations, nearest neighbours and leakage, and writes `<run>/audit/`. `--recorded` evaluates recorded samples. `--final` evaluates the sealed external half and logs each call in `<dataset>/sealed_evaluations.json`. See [reports/isl_images/EXTERNAL_AUDIT.md](reports/isl_images/EXTERNAL_AUDIT.md). |
| Export | `model.onnx` with `signova_labels`, `signova_model_id`, `signova_feature_fingerprint` and `signova_temperature` metadata, plus `labels.json` (`signova-labels/1`: index → gloss, source folders, hands, rejection thresholds), `ood.npz` and `evaluation.json`. The model is registered as a static **candidate**. |
| Deploy | `python -m ml.evaluation.evaluate --deploy <id>`, or **Deploy** in the Training Studio. The running backend reloads the registry, and live Sign → Voice uses the model with the same rejection rules. |

**Original alphabet/number route.** These are the underlying tools, used for the first ISL model.
Caches live in `data/isl_images/` (git-ignored) and the report in `docs/reports/isl_images/REPORT.md`.

| Step | Command | What it does |
|---|---|---|
| Analyse | `python -m ml.datasets.isl_images.analyze --root $DS` | Decodes every image, then checks for corruption, exact duplicates (MD5), near duplicates (dHash), brightness, sharpness and background. |
| Probe | `python -m ml.datasets.isl_images.extract --root $DS --probe 20` | Compares MediaPipe upscale and detection-confidence settings on 20 images per class. |
| Extract | `python -m ml.datasets.isl_images.extract --root $DS --upscale-to 0 --min-detection 0.3` | Up to two hands per image, cached by MD5 and settings in `landmarks.npz`. Re-runs skip finished images. |
| Split | `python -m ml.datasets.isl_images.groups` | The images are video frames, so a random split leaks almost every test image into training (98.6% near-identical). Contiguous 200-frame blocks with 20-frame guard bands bring this down to 6.7%. Second-source images become an `external` test set. |
| Train MLP | `python -m ml.training.train_isl_landmarks` | 159-dim `reference="hands"` features, MLP 256-128-64 + BatchNorm + ReLU + dropout 0.25, AdamW, early stopping, temperature calibration, Mahalanobis unknown-sign gate (`ood.npz`), ONNX export + parity check, registration as a static candidate. |
| CNN baseline | `python -m ml.training.train_isl_cnn --root $DS` | MobileNetV3-Small transfer learning (GPU if available). Registered as kind `image`, **comparison only**. |
| Vocabulary | `python -m ml.datasets.isl_images.register_vocabulary` | Adds `FS_*` and `NUM_*` entries, marked validated against the folder labels only. |
| Live check | `python -m ml.evaluation.live_compare` | Webcam trials for both models. Press a-z or 1-9 to set the target, 0 for "not signing", SPACE to run a 4 s trial, q to quit. |
| Report | `python -m ml.evaluation.isl_report --mlp <id> --cnn <id>` | Rebuilds REPORT.md from the measured JSON. |
| Deploy | `python -m ml.evaluation.evaluate --deploy <static id>` | |

**Why the hands reference?** Alphabet signs in this dataset are often two-handed, and their meaning depends
on where one hand touches the other. Each hand's shape is normalised by its own size, but wrist positions
are kept relative to the midpoint between the two wrists and scaled by mean hand size. Cross-hand fingertip
distances are added, so the layout between the hands survives normalisation. Slots are ordered by image
position, not by MediaPipe's handedness label, which is unreliable on still images. x and z are multiplied
by the camera aspect (`width/height`) because MediaPipe normalises x and y separately.

**What it cannot do:** recognise motion (J and Z are trained as stills), generalise to new signers or
regional variants without more data (see the external-set results), or translate ISL sentences. Do not
train the GRU on sequences faked from still images.

## 10. Language model data (Ollama / Adaption Labs)

The gesture classifiers are trained only locally. The *language* layer (gloss sequence → natural sentence) can be improved with data:

* Approved, consented language corrections are stored as `LanguageExample` rows. Content-hash deduplication applies, and 20 % are held out for evaluation.
* `POST /api/adaptation/datasets/export` writes a quality-filtered JSONL of prompt/completion pairs to `data/adaption_exports/`. The filter rejects empty, over-long, duplicate, out-of-vocabulary and non-consented pairs, and removes training pairs that overlap the held-out set. Each rejection is reported with its reason.
* If Adaption Labs is configured and the user granted `consent_external_upload`, the dataset can be uploaded and adapted through the official SDK. The held-out split is **never uploaded**.
* `POST /api/adaptation/evaluate` scores a model (base Ollama model vs. an adapted model you serve locally) on the held-out split with chrF and exact match.

---

## 11. Reproducibility checklist

* Every model's metadata records: dataset version, sample ids and hashes (through the version manifest), seed, hyper-parameters, feature fingerprint, torch version, device and ONNX parity error.
* The registry (`ml/models/registry.json`) keeps each model's status (candidate → deployed → archived) and a deploy history that rollback uses.
* Re-export an ONNX file from a checkpoint with `python -m ml.training.export_onnx --run-dir ml\models\runs\<model_id>`.

## 12. Automated tests

* `scripts\run_tests.ps1 -Slow` runs the full pipeline (API-triggered training subprocess → candidate → deploy → WebSocket recognition → compare → rollback, plus dynamic training and the insufficient-data path).
* The pipeline tests use **synthetic geometric test fixtures** (`backend/tests/synth.py`). These are not ISL and not a dataset. They exist only to verify that the code works.
