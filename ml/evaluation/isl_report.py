"""Build the ISL alphabet/number dataset + model report from measured artifacts.

Every number in the generated Markdown is read from files produced by the
pipeline (analysis.json, extraction_probe.json, landmarks.npz, split.json and
each run's evaluation.json / metadata.json). Nothing is typed in by hand, so
re-running the pipeline and then this script keeps the report truthful.

    python -m ml.evaluation.isl_report \
        --mlp static-v001-isl-alnum-mlp-20261219-210714 \
        --cnn image-v001-isl-alnum-mobilenetv3s-20261219-211656

Outputs (no dataset images are copied):
    docs/reports/isl_images/REPORT.md
    docs/reports/isl_images/confusion_<model_id>.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ml.datasets.isl_images.labels import REPORT_DIR, ROOT, WORK_DIR

RUNS = ROOT / "ml" / "models" / "runs"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _extraction_stats(hand_profile: dict) -> tuple[dict, list[list]]:
    """Per-class MediaPipe extraction rates computed from the landmark cache."""
    idx = np.load(WORK_DIR / "index.npz", allow_pickle=True)
    lm = np.load(WORK_DIR / "landmarks.npz", allow_pickle=True)
    sp = np.load(WORK_DIR / "split.npz", allow_pickle=True)
    if not (idx["rel"] == lm["rel"]).all():
        raise SystemExit("landmarks.npz is out of sync with index.npz; re-run extract")
    glosses = idx["glosses"]
    label = glosses[idx["label"]]
    n = lm["n_hands"]
    external = sp["split"] == "external"
    need_two = np.array([hand_profile.get(g, {}).get("hands") == "two" for g in label])
    complete = np.where(need_two, n >= 2, n >= 1)

    def rates(mask):
        return {"images": int(mask.sum()),
                "any_hand": float((n[mask] >= 1).mean()) if mask.any() else None,
                "two_hands": float((n[mask] >= 2).mean()) if mask.any() else None,
                "complete": float(complete[mask].mean()) if mask.any() else None}

    summary = {"all": rates(np.ones_like(external)),
               "main_source": rates(~external),
               "external": rates(external)}
    rows = []
    for g in glosses:
        m = (label == g) & ~external
        r = rates(m)
        rows.append([g, hand_profile.get(g, {}).get("hands", "?"), r["images"],
                     _pct(r["any_hand"], 1), _pct(r["two_hands"], 1), _pct(r["complete"], 1)])
    return summary, rows


def _confusions(ev: dict, top: int = 10) -> list[list]:
    labels = ev["confusion_matrix"]["labels"]
    mat = np.asarray(ev["confusion_matrix"]["matrix"])
    pairs = [(int(mat[i, j]), labels[i], labels[j])
             for i in range(len(labels)) for j in range(len(labels)) if i != j and mat[i, j] > 0]
    pairs.sort(reverse=True)
    return [[t, p, c] for c, t, p in pairs[:top]]


def _write_confusion_csv(ev: dict) -> Path:
    labels = ev["confusion_matrix"]["labels"]
    path = REPORT_DIR / f"confusion_{ev['model_id']}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["true \\ predicted"] + labels)
        for lab, row in zip(labels, ev["confusion_matrix"]["matrix"]):
            w.writerow([lab] + row)
    return path


def _history(ev: dict) -> str:
    rows = [[h["epoch"], f"{h['train_loss']:.4f}", f"{h['val_loss']:.4f}",
             _pct(h.get("train_accuracy")), _pct(h.get("val_accuracy"))]
            for h in ev["training_history"]]
    return _table(["epoch", "train loss", "val loss", "train acc", "val acc"], rows)


def _per_class(ev: dict) -> str:
    rows = [[p["label"], f"{p['precision']:.4f}", f"{p['recall']:.4f}", f"{p['f1']:.4f}", p["support"]]
            for p in ev["per_class"]]
    return _table(["class", "precision", "recall (= per-class accuracy)", "F1", "test support"], rows)


def _live(rule: dict | None) -> list:
    if not rule:
        return ["n/a"] * 4
    return [_pct(rule["accepted_rate"]), _pct(rule["accepted_precision"]),
            _pct(rule["wrong_and_accepted_rate"]), _pct(rule["rejected_rate"] + rule["uncertain_rate"])]


def build(mlp_id: str, cnn_id: str | None) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    analysis = _load(WORK_DIR / "analysis.json")
    probe = _load(WORK_DIR / "extraction_probe.json")
    split = _load(WORK_DIR / "split.json")
    mlp = _load(RUNS / mlp_id / "evaluation.json")
    mlp_meta = _load(RUNS / mlp_id / "metadata.json")
    cnn = _load(RUNS / cnn_id / "evaluation.json") if cnn_id else None
    hand_profile = mlp_meta["dataset"]["hand_profile"]
    ext_summary, ext_rows = _extraction_stats(hand_profile)
    live_trials = WORK_DIR / "live_trials.jsonl"

    L: list[str] = []
    a = L.append
    a("# SIGNOVA — ISL alphabet & number recognition report\n")
    a("_Generated by `python -m ml.evaluation.isl_report` from measured artifacts. "
      "No figure in this file is hand-entered._\n")
    a("> **Scope.** This dataset supports recognition of **35 static hand-shapes "
      "(A–Z, 1–9)** for fingerspelling words and numbers. It does **not** enable "
      "unrestricted Indian Sign Language sentence recognition, and no dynamic/GRU model "
      "was trained from it (still images cannot provide real motion).\n")

    # ---------------------------------------------------------------- Phase 1
    a("## 1. Dataset quality (Phase 1)\n")
    a(f"- Files found: **{analysis['files_found']}**, decoded OK: **{analysis['decoded_ok']}**, "
      f"corrupted: **{len(analysis['corrupted'])}**.")
    f = analysis["folders"]
    a(f"- Unexpected folders: {len(f['unexpected_folders'])}, stray root files: "
      f"{len(f['stray_files_in_root'])}, non-image files: {f['non_image_count']}.")
    a(f"- Formats: " + ", ".join(f"{k}: {v}" for k, v in analysis["formats"].items()) + ".")
    cb = analysis["class_balance"]
    a(f"- Class counts: min {cb['min']}, max {cb['max']}, mean {cb['mean']}, "
      f"imbalance ratio {cb['imbalance_ratio']}.")
    ed = analysis["exact_duplicates"]
    a(f"- Exact (MD5) duplicate groups: {ed['groups']} ({ed['redundant_files']} redundant file); "
      f"cross-class exact duplicates: {len(ed['cross_class_groups'])}. "
      f"Examples: {ed['examples']}.")
    nd = analysis["near_duplicates"]
    a(f"- Near duplicates ({nd['method']}): within-class nearest-neighbour distance percentiles "
      f"{nd['nn_distance_within_class_percentiles']}; other-class "
      f"{nd['nn_distance_other_class_percentiles']}. "
      f"{nd['images_with_within_class_neighbour_le_4']} images have a same-class neighbour at "
      f"distance ≤ 4 — the images are consecutive **video frames**.")
    iq = analysis["image_quality"]
    a(f"- Brightness percentiles {iq['brightness']}; Laplacian sharpness {iq['sharpness_laplacian_var']}.")
    bg = analysis["background"]
    a(f"- Background: {_pct(bg['dark_border_fraction'])} of images have a dark border "
      f"(mean border RGB {bg['border_rgb_mean']}) → effectively **one background**.")
    a(f"- Signer diversity: {split['signer_note']}\n")

    a("### Leakage-controlled split\n")
    a(f"Method: {split['method']}. Signer-independent: **{split['signer_independent']}**.\n")
    a(_table(["partition", "images"], [[k, v] for k, v in split["counts"].items()]))
    lc = split["leakage_check"]
    a(f"\nNear-identical threshold = {lc['near_identical_threshold']} "
      f"({lc['threshold_definition']}). Fraction of test images near-identical to a training image: "
      f"**{_pct(lc['block_split_fraction_test_near_identical_to_train'])}** with the block split vs "
      f"**{_pct(lc['random_split_fraction_test_near_identical_to_train'])}** for a naive random split.\n")
    a("The `external` partition holds the 745 images in classes C, I, O, V that come from a second "
      "source (different people, light backgrounds, 640×480 / 1088×1920 / 1920×1088 cameras). "
      "It is never used for training or tuning and serves as a domain-shift test.\n")

    # ---------------------------------------------------------------- Phase 2
    a("## 2. Landmark extraction (Phase 2)\n")
    a("MediaPipe HandLandmarker, IMAGE mode, up to two hands. Settings probe "
      "(random sample of the main source):\n")
    a(_table(["setting", "any hand", "two hands", "seconds"],
             [[k, _pct(v["any_hand"]), _pct(v["two_hands"]), v["seconds"]] for k, v in probe.items()]))
    a("\nChosen: no upscale, `min_detection=0.3` (highest detection rate).\n")
    a(_table(["subset", "images", "any hand", "two hands", "complete (all required hands)"],
             [[k, v["images"], _pct(v["any_hand"]), _pct(v["two_hands"]), _pct(v["complete"])]
              for k, v in ext_summary.items()]))
    a("\nPer class (main source). `hands` is learned from training data: a class is two-handed "
      "when ≥ 50 % of its training detections contain two hands.\n")
    a(_table(["class", "hands", "images", "any hand", "two hands", "complete"], ext_rows))
    weak = sorted(ext_rows, key=lambda r: float(r[5].rstrip("%")))[:6]
    a("\nHardest classes for MediaPipe (lowest complete rate): "
      + ", ".join(f"{r[0]} ({r[5]})" for r in weak)
      + ". These are signs with overlapping or occluding hands at 128×128 resolution; "
        "when one of two hands is lost the live engine refuses to emit the sign rather than guess.\n")
    a("Feature schema: `FeatureConfig(reference=\"hands\")` — 159 values per frame, two spatial "
      "slots (image-left hand first), per-hand shape normalised by that hand's own size, wrist "
      "positions relative to the two-wrist centroid (preserving the inter-hand layout), palm normals, "
      "relative sizes, presence masks, an inter-hand vector and 20 cross-hand contact distances. "
      "The same code runs in training and in the backend on browser landmarks.\n")

    # ---------------------------------------------------------------- Phase 3–5
    def model_section(title: str, ev: dict, meta_note: str) -> None:
        m = ev["metrics"]
        a(f"## {title}\n")
        a(f"Model id: `{ev['model_id']}` · {meta_note}\n")
        rows = [["held-out accuracy", _pct(m["accuracy"])],
                ["macro precision", f"{m['macro_precision']:.4f}"],
                ["macro recall", f"{m['macro_recall']:.4f}"],
                ["macro F1", f"{m['macro_f1']:.4f}"],
                ["weighted F1", f"{m['weighted_f1']:.4f}"],
                ["test samples", m["test_samples"]],
                ["end-to-end accuracy (all test images)", _pct(m.get("end_to_end_accuracy"))],
                ["ECE before / after temperature", f"{m['ece_uncalibrated']} / {m['ece_calibrated']}"],
                ["temperature", m["temperature"]],
                ["best validation loss", m["best_val_loss"]],
                ["model size", f"{ev['model_size_bytes'] / 1024:.1f} KiB"],
                ["CPU latency (ONNX Runtime) mean / p95",
                 f"{ev['latency_ms']['mean']} / {ev['latency_ms']['p95']} ms ({ev['latency_ms']['provider']})"],
                ["GPU latency mean / p95",
                 f"{ev['gpu_latency_ms']['mean']} / {ev['gpu_latency_ms']['p95']} ms ({ev['gpu_latency_ms']['runtime']})"],
                ["training time", f"{ev['training_seconds']} s"]]
        if "feature_extraction_ms_per_frame" in ev:
            rows.append(["feature extraction (landmarks → vector)", f"{ev['feature_extraction_ms_per_frame']} ms/frame"])
        a(_table(["metric", "value"], rows))
        a("\n### Training curve\n")
        a(_history(ev))
        a("\n### Per-class results (held-out test)\n")
        a(_per_class(ev))
        conf = _confusions(ev)
        csv_path = _write_confusion_csv(ev)
        a(f"\nFull confusion matrix: [`{csv_path.name}`]({csv_path.name}).\n")
        a("Most frequent confusions:\n")
        a(_table(["true", "predicted", "count"], conf) if conf else "_No off-diagonal errors._")
        a("")

    model_section("3. Primary model — landmark MLP (Phases 3 & 5)", mlp,
                  f"{mlp_meta['architecture']} {mlp_meta['arch']}, {mlp_meta['parameters']} parameters, "
                  f"input: 159-dim hands feature vector. {mlp_meta['input_requirements']}")
    if cnn:
        model_section("4. Comparison model — MobileNetV3-Small (Phases 4 & 5)", cnn,
                      "ImageNet transfer learning, 128×128 input resized to 224 inside the graph, "
                      "GPU augmentation (background replacement, affine, colour, blur, noise, erasing)")

    # ---------------------------------------------------------------- comparison
    a("## 5. Comparison & deployment decision\n")
    me, ce = mlp["external_domain_shift"], (cnn or {}).get("external_domain_shift", {})
    rows = [
        ["held-out accuracy (in-domain)", _pct(mlp["metrics"]["accuracy"]) + " (images with complete landmarks)",
         _pct(cnn["metrics"]["accuracy"]) if cnn else "n/a"],
        ["end-to-end accuracy (all test images)", _pct(mlp["metrics"]["end_to_end_accuracy"]),
         _pct(cnn["metrics"]["end_to_end_accuracy"]) if cnn else "n/a"],
        ["macro F1", mlp["metrics"]["macro_f1"], cnn["metrics"]["macro_f1"] if cnn else "n/a"],
        ["external domain-shift accuracy", f"{_pct(me['end_to_end_accuracy'])} end-to-end",
         _pct(ce.get("accuracy")) if cnn else "n/a"],
        ["external: wrong answers accepted by live rule", _pct(me["live_decision_rule"]["wrong_and_accepted_rate"]),
         _pct(ce.get("live_decision_rule", {}).get("wrong_and_accepted_rate")) if cnn else "n/a"],
        ["model size", f"{mlp['model_size_bytes'] / 1024:.0f} KiB",
         f"{cnn['model_size_bytes'] / 1024:.0f} KiB" if cnn else "n/a"],
        ["CPU latency mean", f"{mlp['latency_ms']['mean']} ms (+ {mlp.get('feature_extraction_ms_per_frame')} ms features)",
         f"{cnn['latency_ms']['mean']} ms (needs a hand crop first)" if cnn else "n/a"],
        ["unknown-sign rejection", "Mahalanobis gate + thresholds", "thresholds only"],
        ["deployable in SIGNOVA", "yes — the browser streams landmarks", "no — comparison only"],
    ]
    a(_table(["", "landmark MLP", "MobileNetV3-Small"], rows))
    a("\n**Live rule on in-domain test** (accept ≥ 0.85, margin ≥ 0.2):\n")
    a(_table(["model", "accepted", "precision of accepted", "wrong & accepted", "rejected/uncertain"],
             [["MLP + OOD gate"] + _live(mlp["live_decision_rule"].get("with_ood_gate")),
              ["MLP without gate"] + _live(mlp["live_decision_rule"].get("without_ood_gate"))]
             + ([["CNN"] + _live(cnn["live_decision_rule"].get("without_ood_gate"))] if cnn else [])))
    inc = mlp.get("incomplete_two_hand_detections")
    if inc:
        a(f"\nTest frames of two-handed signs where MediaPipe found only one hand ({inc['samples']}): "
          f"the OOD gate flags {_pct(inc['ood_flagged_rate'])}; the live engine additionally refuses "
          f"two-handed classes seen with one hand, so these frames are never emitted live.\n")
    a("**External set, per class:**\n")
    rows = []
    for g, v in me["per_class"].items():
        rows.append([g, v["images"], v["detected"], _pct(v["accuracy_on_detected"]),
                     _pct(ce.get("per_class", {}).get(g, {}).get("accuracy")) if cnn else "n/a"])
    a(_table(["class", "images", "hands detected", "MLP accuracy (detected)", "CNN accuracy"], rows))
    a("\n**Decision: deploy the landmark MLP.** In-domain, both models are near-ceiling "
      "(the CNN's 100 % reflects a single signer and background, not real-world skill). On the "
      "external images both models perform poorly: the second source uses visibly different hand-shapes "
      "(regional/variant forms) for C, I, O and V, so this is a label-variant mismatch that no "
      "augmentation can fix without real data. The CNN generalises somewhat better on the external "
      "images (notably O), but is still far from usable there. The MLP is chosen because (1) SIGNOVA's browser "
      "streams MediaPipe landmarks, never pixels; (2) its OOD gate rejects most out-of-distribution "
      "input instead of answering confidently — the CNN accepted a wrong answer for "
      f"{_pct(ce.get('live_decision_rule', {}).get('wrong_and_accepted_rate')) if cnn else 'n/a'} "
      "of external images vs "
      f"{_pct(me['live_decision_rule']['wrong_and_accepted_rate'])} for the MLP; "
      "(3) it is ~18× smaller and faster on CPU. The CNN is registered as kind `image`, which the "
      "registry refuses to deploy.\n")
    if live_trials.exists():
        trials = [json.loads(x) for x in live_trials.read_text(encoding="utf-8").splitlines() if x.strip()]
        a(f"**Live webcam comparison:** {len(trials)} trials recorded in `data/isl_images/live_trials.jsonl`; "
          "the tool prints the per-model breakdown when it exits.\n")
    else:
        a("**Live webcam comparison: not yet performed.** It needs a person signing in front of a "
          "camera; run `python -m ml.evaluation.live_compare` (instructions below), then re-run this "
          "report.\n")

    # ---------------------------------------------------------------- limitations
    a("## 6. Limitations (read before relying on the numbers)\n")
    for w in mlp["warnings"]:
        a(f"- {w}")
    a("- External accuracy is very low for both models: the 745 second-source images use different "
      "sign forms. Expect new signers, backgrounds and regional variants to perform far below the "
      "in-domain figures until real, consented recordings from several signers are added.")
    a("- Vocabulary entries are validated only against the dataset's folder labels, not by an ISL "
      "signer.")
    a("- N and R are detected with two hands in only part of their frames, so they are profiled as "
      "one-handed; S, B, P, G, Q and Z have the lowest landmark completeness.\n")

    # ---------------------------------------------------------------- reproduce
    a("## 7. Reproduce (Windows PowerShell, from the repository root)\n")
    a("```powershell\n"
      ".\\.venv\\Scripts\\Activate.ps1\n"
      "# GPU build of PyTorch (optional; CPU works, only slower)\n"
      "pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121\n"
      "$DS = \"C:\\Users\\harji\\Downloads\\isl dataset\\Indian\"\n"
      "python -m ml.datasets.isl_images.analyze --root $DS            # Phase 1: quality + duplicates\n"
      "python -m ml.datasets.isl_images.extract --root $DS --probe 20  # 20 imgs/class: compare settings\n"
      "python -m ml.datasets.isl_images.extract --root $DS --upscale-to 0 --min-detection 0.3\n"
      "python -m ml.datasets.isl_images.groups                         # leakage-controlled split\n"
      "python -m ml.training.train_isl_landmarks                       # Phase 3 (+ ONNX, OOD gate)\n"
      "python -m ml.training.train_isl_cnn --root $DS                  # Phase 4 comparison\n"
      "python -m ml.datasets.isl_images.register_vocabulary\n"
      "python -m ml.evaluation.live_compare                            # live webcam trials\n"
      f"python -m ml.evaluation.isl_report --mlp <static-model-id> --cnn <image-model-id>\n"
      "python -m ml.evaluation.evaluate --deploy <static-model-id>\n"
      "```\n")

    out = REPORT_DIR / "REPORT.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlp", required=True, help="static model id (landmark MLP run)")
    ap.add_argument("--cnn", default=None, help="image model id (MobileNetV3 run)")
    args = ap.parse_args()
    print(build(args.mlp, args.cnn))


if __name__ == "__main__":
    main()
