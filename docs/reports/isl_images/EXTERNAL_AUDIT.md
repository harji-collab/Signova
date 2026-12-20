# External-set audit of the static ISL image classifier (2026-12-20)

**Question.** `static-v003-img-20261220-035945` reaches 99.71 % on the internal test split but only
2.15 % on 744 other-source ("external") images, with 0 % accepted precision. Is the pipeline wrong,
or the data?

**Short answer.** No pipeline bug was found in label mapping, class indices, hand-slot ordering,
coordinate normalisation, landmark order or feature extraction. The low external accuracy has
three causes:
1. The external images use **different sign conventions** for two of their four letters.
2. They use **different handshape variants** for the other two.
3. The training data is **one signer, one recording per sign**.

The audit did find one real defect that matters for live use. The unknown-sign gate was not consistent
with the classifier: it rejected 99 % of correctly classified mirrored hands. A right-handed person in
front of SIGNOVA's (unmirrored) webcam shows mirror images of the training hands. The classifier was
also fragile to side views. Both are corrected in the candidate `static-v004-img-20261220-042223`,
together with rejection of incomplete two-handed signs. Its weaker point is that it rejects unseen
handshape variants less often.

Everything below was measured with `python -m ml.evaluation.external_audit` on dataset
`isl-alphabet-numbers-20261220-035759`. Nothing is simulated, except where a row says
"transformed real landmarks".

## 1. Evaluation protocol

* The 744 external images (files not named as video frames) were split deterministically into
  halves. Each class and each file-name pattern was split into contiguous halves:
  * **external_dev** (373 images): used for all diagnosis below
  * **external_sealed** (371 images): evaluated only by `external_audit --final`, which logs every call
    in `data/image_datasets/<id>/sealed_evaluations.json`
* The corrected model's settings were fixed **before** the sealed half was evaluated. The ledger has
  2 entries. The second re-ran the identical models only to record which classes the wrong accepts
  came from; its numbers are identical to the first.
* Live-rule numbers come from the real engine (`predict_once`: `decide` + `guard_static`). This
  includes the unknown-sign gate and the two-hands-required rule.

## 2. What was checked

| Check | Result |
|---|---|
| Folder → gloss → dataset index → model output index | 0 mismatches. `labels.json`, ONNX metadata and the registry list the same labels in the same order. |
| External folders | `C→FS_C`, `I→FS_I`, `O→FS_O`, `V→FS_V`: mapped correctly |
| Training vs live feature path (`static_features` over an 8-frame hold, camera aspect) | max difference 9.5e-7 on 900 images, i.e. float rounding |
| MediaPipe left/right labels swapped | features identical (max difference 0): hands are ordered by image position |
| Aspect correction | per-image `width/height` from the image size. The landmark overlays align on 128×128, 640×480, 1088×1920 and 1920×1088 images. |
| ONNX vs PyTorch | max probability difference 3.9e-7 (v003), 2.4e-7 (v004) |
| Feature fingerprint (model vs code) | identical (`658a6f7bdb27`) |
| Label permutation | The best one-to-one relabelling of the external classes reaches 70 %: C→R, I→NUM_1, O→U, V→NUM_2. That is not an index shift. The same labels give 99.7 % on the internal test, and the pairs match the convention findings below. |
| Mirroring / rotating the external hands (v003) | 1.4–4.3 % accuracy: no hidden transform repairs them |
| Model-free check (5 nearest training images) | 3.2 % on external_dev: the training data itself places these hands nearest to other signs |
| Leakage | Frame-block split: 6.7 % of test images are near-identical to a training image (random split: 99.0 %). By perceptual hash it is 88.3 %: same signer, background and session. |
| Signers | no signer metadata; the main source is one person against one dark background, one continuous recording per sign |

## 3. Root causes

**1. Different sign conventions (I, V).** The images, the model and the nearest neighbours agree:
* External **I** is an upright index finger with the palm forward. In this dataset that is
  **NUM_1**; this dataset's FS_I is a diagonal index finger. Result: 89/89 predicted NUM_1. Rotating
  those hands by 45° makes v004 call 86 of the 89 FS_I, so the two signs differ here mainly by tilt.
* External **V** is a palm-forward V with the thumb over the ring and little fingers. That is exactly
  this dataset's **NUM_2**; this dataset's FS_V is seen from the back of the hand. Result: 37/42
  (v003) and 40/42 (v004) predicted NUM_2.

No retraining on this dataset can turn these images into I and V. They are correctly recognised as
the handshapes this dataset calls 1 and 2.

**2. Different handshape variants and viewpoints (C, O).**
* External C is a whole-hand C; the dataset's C is formed with the index finger and thumb.
* External O is a thumb-index ring; the dataset's O is a flat O seen from the side.
* The photos are 640×480 against a light wall; the training images are 128×128 against dark cloth.
* 55 % of the external C images have no hand detected, because the hand fills or leaves the frame.

The out-of-distribution distance (v003 gate) of the external C and O hands has a median of 40.2 and
37.5, against 6.2 on the test split (threshold 20.3). They are shapes the model never saw.

**3. One signer, one session per sign.** The internal test measures unseen frames of the same
recordings. It cannot measure new people, and the model learns this signer's exact hand pose.
v003 drops to **65.5 %** when the same test hands are seen 30° from the side (transformed real
landmarks).

**4. Defect: the unknown-sign gate was not mirror-consistent.**
* The classifier was trained with mirrored copies and classifies mirrored test hands at 99.98 %.
* The Mahalanobis gate was fitted on unmirrored images only, and **accepts 1.1 % of them**.
* The deployed `static-v001` behaves the same: 1.09 %.
* In the training images the palm-forward "5" has its thumb on the image's left. A right hand seen by
  an unmirrored webcam has it on the right. So **a right-handed user's hands are mirror images of the
  training hands**, and v001/v003 would reject almost all of that user's correct signs as "hand shape
  unlike any trained sign".
* (MediaPipe's handedness label does not affect these features; see section 2.)

**5. Defect: incomplete two-handed signs were read as one-handed signs.**
* When MediaPipe sees only one hand of a two-handed sign, the visible hand can look like a one-handed
  sign: one hand of Y looks like C.
* v003 accepted 10.9 % of such real test images as a wrong sign: 22 × Y→C.

## 4. Corrections (all in `ml/training/train_isl_landmarks.py`, now the defaults)

* **Realistic landmark augmentation** (`--augment realistic`, `ml/datasets/isl_images/dataset.py`):
  * camera viewpoint: yaw/pitch ±20°, roll ±15°
  * finger length ±8 %, palm width ±8 %
  * finger articulation ±8°, a rigid rotation about each finger's base joint, so bone lengths are kept
  * relative pose of the two hands: ±10°, ±8 % of hand size, ±7 % scale
  * aspect stretch, mirroring and landmark noise
  * Roll stays at ±15° because FS_I and NUM_1 differ mainly by tilt here.
  * The magnitudes were set in advance, not tuned on any test or external image.
* **Unknown-sign gate consistent with the classifier** (`--gate-fit augmented`):
  * fitted on each training image plus one augmented copy, with mirrored copies as separate
    components per class
  * threshold = 0.95 quantile of validation images plus one augmented copy each
* **`_NONE` class from real one-hand detections** (`--partial-negatives on`):
  * 685 real training-split images where MediaPipe found only one hand of a two-handed sign
  * plus 1,472 one-hand copies of complete training images (92 for each of the 16 two-handed signs)
  * Taught as "not a complete sign", never emitted.
  * Validated and tested only on **real** one-hand detections.
* **Metrics:** a `_NONE` prediction for a sign counts as a miss for that sign; `_NONE` itself is not
  averaged into macro scores unless the test set contains `_NONE` images.
* **Evaluation:**
  * live-rule numbers come from the engine
  * robustness to mirrored / tilted / side views
  * external images reported on `external_dev` only, with automatic convention-conflict flags
  * a signer-independent check on recorded Training Studio samples (`--samples-dir`, or
    `external_audit --recorded`)
* **Tried and rejected:** a class-conditional gate, i.e. per-class thresholds on the predicted class.
  On external_dev it changed C/O wrong-accepts from 10.7/16.1 % to 10.7/16.1 %, and it lowered
  valid-sign acceptance by about 1–2 points. Not adopted.

## 5. Results

| | v001 (deployed) | v003 (your run) | **v004 (corrected)** |
|---|---|---|---|
| Internal test accuracy (5,592 complete detections) | 99.71 % | 99.71 % | **99.73 %** |
| Internal macro precision / recall / F1 | 99.13 / 99.72 / 0.9938 | 99.13 / 99.72 / 0.9938 | **99.77 / 99.73 / 0.9974** |
| End-to-end (no-hand images count as errors) | 94.85 % | 94.85 % | 94.85 % |
| Best validation accuracy | 97.38 % | 97.38 % | 97.43 % |
| Live rule on test: accepted / wrong & accepted | 97.1 % / 0 % | 97.1 % / 0 % | **98.0 % / 0 %** |
| One hand of a two-handed sign (202 real images): wrong & accepted | 10.9 % | 10.9 % | **0 %** |
| Mirrored test hands: accuracy / gate accepts | 99.98 % / **1.1 %** | 99.98 % / **1.1 %** | **99.96 % / 96.4 %** |
| Test hands rolled ±15°: gate accepts | 84.1 % | 84.1 % | **95.5 %** |
| Test hands viewed 30° from the side: accuracy | 65.5 % | 65.5 % | **99.8 %** |
| external_dev (280 with hands): accuracy | 2.1 % | 2.1 % | 2.5 % |
| external_dev: wrong & accepted | 13.6 % | 13.6 % | 53.6 % |
| **external_sealed** (278 with hands): accuracy | 2.16 % | 2.16 % | 1.44 % |
| **external_sealed: wrong & accepted** | 9.35 % | 9.35 % | 47.1 % |
| └ of which convention conflicts (I→NUM_1, V→NUM_2) | 26 | 26 | 120 |
| └ of which C/O variants accepted as another sign | 0 / 144 | 0 / 144 | **11 / 144 (7.6 %)** |
| Recorded signers (new person, webcam) | not measured | not measured | not measured |

v001 and v003 rows are identical because they share the data, split, seed and code path. The
"transformed real landmarks" rows were computed by `robustness_check` on the same 5,592 test images
for every model.

**How to read the external rows.**
* 120 of v004's 131 sealed wrong accepts are external I and V hands recognised as the handshape
  this dataset calls 1 and 2. v003 rejected most of the I images only because they are mirrored
  relative to the training "1", the same mechanism that would reject a right-handed user's signs.
* The honest regression is the **11/144 C/O variant images** that v004 now accepts as another
  letter, against 0 for v003. A model that accepts both hands also accepts more unseen shapes.
  Only more signers and `_NONE` data can reduce that.

## 6. What this model still cannot do

* Recognise people who sign these letters differently from the reference images: other conventions
  or variants. Accuracy on such images stays near 0 % for every model.
* Show any measured signer-independent accuracy. The dataset has one signer, and no recorded samples
  of other people exist yet.
* Recognise motion (J and Z are trained as stills), or sentences.

**To get there:**
1. Record 5–10 samples per sign of yourself and others in the Training Studio, following the
   dataset's reference handshapes.
2. Evaluate with `python -m ml.evaluation.external_audit --model-id <id> --recorded`.
3. To support other variants, add them as training images in `sign\signer\` folders. The import then
   uses a signer-independent split.
4. Record `_NONE` samples (resting hands, transitions, other gestures).

## 7. Reproduce

```powershell
cd C:\Users\harji\Desktop\SIGNOVA
$DS = "data\image_datasets\isl-alphabet-numbers-20261220-035759"
.\.venv\Scripts\python -m ml.evaluation.external_audit --work $DS --model-id static-v003-img-20261220-035945 --model-id static-v004-img-20261220-042223
# outputs per model: ml\models\runs\<id>\audit\external_audit.json, external_confusion.png/.csv, external_failures.png
```
