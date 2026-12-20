# Training a static ISL classifier from an image dataset

This guide covers importing a folder of labelled sign **photos**, extracting MediaPipe hand landmarks,
training the static (handshape) MLP on your GPU, and deploying it to live Sign → Voice. Everything runs
locally and needs no paid APIs or cloud services.

> **Scope.** A still-image dataset teaches **static handshapes only**, for example the ISL alphabet and
> numbers. It does not teach signs that need movement, and it is not sentence-level ISL. Do not train the
> dynamic GRU on sequences faked from still images.

## How it works

```
image folder ──▶ import (Training Studio or CLI)                        data/image_datasets/<id>/
  <sign>/*.jpg     1 map folders → Sign Dictionary glosses              request.json, manifest.json
                   2 decode every image: reject corrupt/tiny,           index.npz      (hashes, labels, signers)
                     drop exact duplicates, reject label conflicts      landmarks.npz  (MediaPipe, ≤ 2 hands)
                   3 MediaPipe Hand Landmarker (IMAGE mode, 2 hands),   split.npz/json (leakage-safe split)
                     cached by file hash, reused across imports         import_report.json, rejected.csv
                   4 leakage-safe split (+ measured leakage)
                   5 report: per-sign counts, failed detections
               ──▶ train (ml.training.train_isl_landmarks)              ml/models/runs/<model id>/
                   hands-only features (same code as live inference)    model.onnx  (+ labels in metadata)
                   MLP 256-128-64, AdamW, class weights, augmentation,  labels.json (class-label mapping)
                   early stopping, temperature calibration,             ood.npz     (unknown-sign gate)
                   Mahalanobis unknown-sign gate, ONNX + parity check   evaluation.json, metadata.json
               ──▶ registered as a CANDIDATE ──▶ you deploy it explicitly ──▶ live Sign → Voice
```

### Folder layout

```
my_dataset\
  A\  0.jpg 1.jpg …                         one folder per sign
  B\  …
  7\  …
  thank you\  …                             word signs: the folder name matches a gloss or English word
  _NONE\  …                                 optional: non-signs / resting hands (improves rejection)
  A\signer01\*.jpg                          optional: one sub-folder per signer …
  signers.csv                               … or a CSV: path,signer (path relative to the dataset folder)
```

**Folder → sign mapping**, tried in order:
1. an explicit mapping
2. `_NONE`
3. a single letter or digit (`A` → `FS_A`, `7` → `NUM_7`)
4. the gloss id (`thank you` → `THANK_YOU`)
5. an English word or synonym in the Sign Dictionary (`thanks` → `THANK_YOU`)

Folders that match nothing are skipped and reported. With *add missing signs* they are instead added as
**unvalidated** dictionary entries. Strict mode trains only **validated** signs, so validate new signs
in the Sign Dictionary first.

### What gets rejected or flagged (`rejected.csv`)

| Category | Severity | Meaning |
|---|---|---|
| `invalid_image`, `too_small` | rejected | The file does not decode fully (corrupt or truncated), or its shortest side is under 32 px. |
| `duplicate` | rejected | A byte-identical copy within the same sign. One copy is kept. |
| `label_conflict` | rejected | The identical image appears under two different signs. Both copies are dropped. |
| `not_image`, `too_deep` | rejected | The file is not an image, or it sits deeper than `sign/signer/`. |
| `no_hand` | flagged | MediaPipe found no hand. The image is excluded from training but **counted as an error** in end-to-end test accuracy. |
| `incomplete` | flagged | Only one hand was found for a sign that is two-handed in this dataset. Excluded from training. |
| `extraction_error` | flagged | MediaPipe raised an error on this image. |

### Preventing data leakage

The import chooses the first split strategy that applies:
1. **`signer_holdout`.** Every image has a signer and there are ≥ 3 signers: whole signers are held out
   for validation and test. This is the only strategy that measures accuracy on **new people**.
2. **`frame_blocks`.** File names are video-frame numbers: contiguous blocks plus guard bands. Images
   whose names are not frame numbers form an external test set.
3. **`near_duplicate_groups`.** Otherwise, perceptual-hash clusters are assigned to splits as whole
   clusters, so near-identical photos never straddle train and test.

Leakage is **measured**, never assumed. On your dataset, 6.7% of test images are still near-identical to
a training image, against 99.0% for a random split.

## A. Training Studio (UI)

1. Start the app: `.\scripts\run_backend.ps1` and `.\scripts\run_frontend.ps1`, then open
   <http://localhost:5173> → **Training Studio**.
2. **Bulk Image Dataset Import**:
   - paste the folder path, for example `C:\Users\harji\Downloads\isl dataset\Indian`
   - leave *Min detection conf.* at 0.3 and *Split* at `auto`
   - click **Import Dataset**
   - Progress runs scanning → analyzing → extracting → splitting → done.
3. Open **Report** to review:
   - the sign mapping, hands detected per sign, and the train/val/test counts
   - the leakage check and warnings
   - the rejected and flagged images
4. Click **Use for training**. Under **Training Configuration**:
   - *Training Data* switches to *Imported image dataset*
   - the recommended settings fill in: 100 epochs, batch 128, patience 10, 2 augmentation copies
   - choose device `auto` or `cuda`
   - click **Start STATIC Training**
5. **Training Execution** shows the epoch, loss and accuracy curves, and validation precision, recall
   and F1 live. When the job finishes, it shows the **held-out test evaluation**:
   - accuracy and macro precision/recall/F1
   - the live rejection rates
   - the per-sign table and the confusion matrix
6. Under *Registered Model Candidates*, click **Deploy**. Sign → Voice uses the model immediately; send
   the camera aspect ratio, which the app already does.

## B. PowerShell: command line

```powershell
cd C:\Users\harji\Desktop\SIGNOVA

# 0. Check the GPU and the MediaPipe model (one-time setup; already done on this machine)
.\.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.\.venv\Scripts\python scripts\download_assets.py

# 1. Import. Prints the folder→sign mapping and the dataset id. Landmarks already extracted for the same
#    files are reused from the cache.
.\.venv\Scripts\python -m ml.datasets.isl_images.importer --root "C:\Users\harji\Downloads\isl dataset\Indian" --name "ISL alphabet numbers"
#    options: --map "thank you=THANK_YOU"  --add-missing-signs  --min-detection 0.3  --split auto|signer|sequence|group  --workers 6

$DS = (Get-ChildItem data\image_datasets -Directory | Sort-Object CreationTime | Select-Object -Last 1).Name
(Get-Content "data\image_datasets\$DS\import_report.json" -Raw | ConvertFrom-Json).totals | Format-List
Import-Csv "data\image_datasets\$DS\rejected.csv" | Group-Object category | Select-Object Name, Count

# 2. Train (CUDA). Only validated signs with >= --min-per-class complete training images are used.
#    Defaults: realistic augmentation, _NONE learned from real one-hand detections, unknown-sign gate
#    fitted consistently with the classifier (see section D). The first models used:
#    --augment basic --partial-negatives off --gate-fit plain
.\.venv\Scripts\python -m ml.training.train_isl_landmarks --work "data\image_datasets\$DS" --epochs 100 --batch-size 128 --lr 0.001 --patience 10 --aug-copies 2 --device cuda

# 3. Evaluate
$M = (Get-ChildItem ml\models\runs -Directory -Filter "static-*-img-*" | Sort-Object CreationTime | Select-Object -Last 1).Name
.\.venv\Scripts\python -m ml.evaluation.evaluate --list
.\.venv\Scripts\python -m ml.evaluation.evaluate --model-id $M
(Get-Content "ml\models\runs\$M\evaluation.json" -Raw | ConvertFrom-Json).metrics | Select-Object accuracy, macro_precision, macro_recall, macro_f1, end_to_end_accuracy
Get-Content "ml\models\runs\$M\labels.json"

# 4. Deploy (replaces the current static model), or roll back
.\.venv\Scripts\python -m ml.evaluation.evaluate --deploy $M
.\.venv\Scripts\python -m ml.evaluation.evaluate --rollback static
```

## C. PowerShell: REST API (backend running on port 8000)

```powershell
$api = "http://127.0.0.1:8000"

# 1. Import and wait
$body = @{ root_path = "C:\Users\harji\Downloads\isl dataset\Indian"; name = "ISL alphabet numbers" } | ConvertTo-Json
$ds = Invoke-RestMethod -Method Post -Uri "$api/api/datasets/images/import" -ContentType "application/json" -Body $body
do { Start-Sleep -Seconds 2; $d = Invoke-RestMethod "$api/api/datasets/images/$($ds.id)"; "$($d.status) $($d.progress.phase) $($d.progress.done)/$($d.progress.total)" } while ($d.status -eq "running")
$d.totals | Format-List
$d.readiness | Format-List
Invoke-RestMethod "$api/api/datasets/images/$($ds.id)/rejected?category=no_hand&limit=20" | Select-Object -ExpandProperty items

# 2. Train and wait
$train = @{ kind = "static"; source = "images"; image_dataset = $ds.id; epochs = 100; batch_size = 128; learning_rate = 0.001; patience = 10; augment_copies = 2; device = "cuda" } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri "$api/api/training/start" -ContentType "application/json" -Body $train
do { Start-Sleep -Seconds 2; $s = Invoke-RestMethod "$api/api/training/status"; if ($s.active) { $s.active.progress.message } } while ($s.active)
$j = Invoke-RestMethod "$api/api/training/jobs/$($job.id)"; "$($j.status) $($j.model_id) $($j.error)"

# 3. Evaluate
$ev = Invoke-RestMethod "$api/api/evaluation/metrics?model_id=$($j.model_id)"
$ev.metrics | Select-Object accuracy, macro_precision, macro_recall, macro_f1, end_to_end_accuracy
$ev.live_decision_rule.with_ood_gate
$ev.warnings

# 4. Deploy
$dep = @{ confirm = $true; notes = "image dataset MLP" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$api/api/models/$($j.model_id)/deploy" -ContentType "application/json" -Body $dep
(Invoke-RestMethod "$api/api/models").static.deployed.id
```

## D. Validate, retrain, evaluate and deploy the corrected model (PowerShell)

Why the first models scored about 2 % on other-source images, and what was changed, is explained in
[reports/isl_images/EXTERNAL_AUDIT.md](reports/isl_images/EXTERNAL_AUDIT.md). In short:
* the external I and V images use other sign conventions;
* the external C and O images are handshape variants the dataset does not contain;
* the training data is a single signer;
* the unknown-sign gate rejected mirrored hands, i.e. a right-handed webcam user.

```powershell
cd C:\Users\harji\Desktop\SIGNOVA
$DS   = "data\image_datasets\isl-alphabet-numbers-20261220-035759"
$BASE = "static-v003-img-20261220-035945"          # baseline: kept as a candidate, never modified

# 1. Validate: automated tests (incl. import -> train -> ONNX -> live engine) and the root-cause audit
.\scripts\run_tests.ps1 -Slow
.\.venv\Scripts\python -m ml.evaluation.external_audit --work $DS --model-id $BASE
#    -> ml\models\runs\$BASE\audit\ external_audit.json, external_confusion.png/.csv, external_failures.png

# 2. Retrain with the corrected defaults (about 5 minutes on the RTX 3050)
.\.venv\Scripts\python -m ml.training.train_isl_landmarks --work $DS --epochs 100 --batch-size 128 --lr 0.001 --patience 10 --device cuda
$NEW = (Get-ChildItem ml\models\runs -Directory -Filter "static-*-img-*" | Sort-Object CreationTime | Select-Object -Last 1).Name

# 3. Evaluate: baseline and new model side by side (same code, same data, external_dev half only)
.\.venv\Scripts\python -m ml.evaluation.external_audit --work $DS --model-id $BASE --model-id $NEW
#    signer-independent check: record 5-10 samples per sign of yourself in the Training Studio first
.\.venv\Scripts\python -m ml.evaluation.external_audit --model-id $NEW --recorded
#    final check on the SEALED half: only after every setting is fixed. Each call is logged in
#    $DS\sealed_evaluations.json. Never pick settings from these numbers.
.\.venv\Scripts\python -m ml.evaluation.external_audit --work $DS --final --model-id $BASE --model-id $NEW --note "final check"

# 4. Deploy only after trying it live in Sign -> Voice. Rollback restores the previous static model.
.\.venv\Scripts\python -m ml.evaluation.evaluate --deploy $NEW
.\.venv\Scripts\python -m ml.evaluation.evaluate --rollback static
```

## Results on the ISL alphabet/number dataset (measured 2026-12-20)

These figures come from a run of this pipeline on `C:\Users\harji\Downloads\isl dataset\Indian`, via
`static-v002-img-20261220-033926` on the RTX 3050 (85 s, early stop at epoch 24):

| | |
|---|---|
| Images | 42,745 scanned, 0 corrupt, 1 duplicate dropped, 516 with no hand detected, 1,731 with only 1 of 2 hands |
| Split | frame blocks (200/20); 6.7% of test images near-identical to training (random split: 99.0%). By the coarser perceptual-hash measure it is 88.3% (random: 99.8%), because the signer and background are the same |
| Held-out test (5,592 images, 35 signs) | accuracy 99.71%, macro precision 99.13%, recall 99.72%, F1 0.9938 |
| End-to-end, including images with no detected hand | 94.85% |
| Live rule + unknown-sign gate on test images | 97.1% accepted, 0% wrong-and-accepted |
| **Other people and cameras** (744 external images: C, I, O, V) | **2.2% accuracy on detected hands**; 88% rejected as unknown, but 11% accepted wrongly |
| CPU ONNX inference | 0.057 ms per prediction |

These numbers are identical to the deployed `static-v001` model, because the data, split and seed are the
same. **The model has not been shown to work for new signers.** The dataset has no signer metadata and the
main source is one signer and background per class. To get a model that generalises:
- record or collect several signers
- put each signer's images in their own sub-folder
- re-import; the split becomes `signer_holdout`, and the metrics then measure new people
