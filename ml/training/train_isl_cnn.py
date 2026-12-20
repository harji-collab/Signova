"""Phase 4 - comparison model: MobileNetV3-Small (ImageNet transfer learning) on the raw images.

Same leakage-safe split as the landmark MLP (data/isl_images/split.npz), so results are directly
comparable. GPU (CUDA) is used when available, otherwise CPU.

    python -m ml.training.train_isl_cnn --root "C:\\Users\\harji\\Downloads\\isl dataset\\Indian"

Augmentation (GPU, per sample) is chosen to NOT change a sign's meaning:
  * background randomisation: dark background pixels replaced by random colours / smooth noise
    (the dataset has one dark background; this is the main robustness lever)
  * small rotation (+/-12 deg), scale, translation; horizontal flip (= the same letter signed
    left-handed, consistent with the landmark model's mirroring)
  * brightness / contrast / saturation jitter, occasional grayscale, blur, sensor noise, small
    random erasing (occlusion)
  No vertical flips, large rotations or crops that could remove a hand.

The model is registered as kind "image" (comparison-only): SIGNOVA's live pipeline streams
landmarks, never camera images, so this model cannot be deployed into the recognition engine.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.datasets.isl_images import dataset as D
from ml.datasets.isl_images.labels import WORK_DIR
from ml.evaluation.metrics import classification_report, expected_calibration_error
from ml.models.classifier import softmax
from ml.models.registry import ModelRegistry
from ml.training.train_isl_landmarks import selective_report
from ml.training.trainer import fit_temperature, set_seed

ROOT = Path(__file__).resolve().parents[2]
IMG = 128
OPSET = 17


def _load_one(path: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        a = np.asarray(im)
    h, w = a.shape[:2]
    if h != w:  # letterbox to square with edge replication (keeps the whole hand, no distortion)
        d = abs(h - w)
        pad = ((d // 2, d - d // 2), (0, 0), (0, 0)) if h < w else ((0, 0), (d // 2, d - d // 2), (0, 0))
        a = np.pad(a, pad, mode="edge")
    if a.shape[0] != IMG:
        a = np.asarray(Image.fromarray(a).resize((IMG, IMG), Image.BILINEAR))
    return a


def load_images(root: Path, rel: np.ndarray, work: Path) -> np.ndarray:
    cache = work / f"images{IMG}.npy"
    meta = work / f"images{IMG}.json"
    key = {"n": int(len(rel)), "first": str(rel[0]), "last": str(rel[-1]), "img": IMG}
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == key:
        return np.load(cache, mmap_mode="r")
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        arr = np.stack(list(ex.map(_load_one, [str(root / r) for r in rel], chunksize=256)))
    np.save(cache, arr)
    meta.write_text(json.dumps(key))
    print(f"decoded {len(arr)} images in {time.time() - t0:.1f}s -> {cache}")
    return arr


def build(n_classes: int, pretrained: bool = True):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    class ImageClassifier(nn.Module):
        """Input: float RGB (B, 3, H, W) in [0, 1]. Resizing + ImageNet normalisation are inside the graph."""

        def __init__(self):
            super().__init__()
            w = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = mobilenet_v3_small(weights=w)
            self.backbone.classifier[3] = nn.Linear(self.backbone.classifier[3].in_features, n_classes)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            return self.backbone((x - self.mean) / self.std)

    return ImageClassifier()


def gpu_augment(x, gen):
    """x: float (B,3,H,W) in [0,1] on device -> augmented batch (per-sample random parameters)."""
    import torch
    from torch.nn import functional as F

    B, _, H, W = x.shape
    dev = x.device

    def U(lo, hi, *shape):
        return torch.rand(*(shape or (B,)), device=dev, generator=gen) * (hi - lo) + lo

    # background randomisation (p=0.5)
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    thr = U(0.10, 0.22).view(B, 1, 1)
    mask = torch.sigmoid((thr - luma) * 40).unsqueeze(1)
    solid = U(0, 1, B, 3, 1, 1).expand(B, 3, H, W)
    noise = F.interpolate(U(0, 1, B, 3, 4, 4), size=(H, W), mode="bilinear", align_corners=False)
    bg = torch.where(U(0, 1, B, 1, 1, 1) < 0.5, solid, noise)
    use = (U(0, 1, B, 1, 1, 1) < 0.5).float()
    x = x * (1 - mask * use) + bg * mask * use
    # geometry: rotation, scale, translation, horizontal flip
    th = U(-12, 12) * np.pi / 180
    sc = U(0.85, 1.10)
    flip = torch.where(U(0, 1) < 0.5, -1.0, 1.0)
    tx, ty = U(-0.08, 0.08), U(-0.08, 0.08)
    cos, sin = torch.cos(th) / sc, torch.sin(th) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # colour
    x = x * U(0.65, 1.35).view(B, 1, 1, 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * U(0.7, 1.3).view(B, 1, 1, 1) + m
    g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - g) * U(0.7, 1.3).view(B, 1, 1, 1) + g
    x = torch.where(U(0, 1, B, 1, 1, 1) < 0.1, g.expand_as(x), x)
    # blur (p=0.2), noise, small occlusion (p=0.2)
    blur = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    x = torch.where(U(0, 1, B, 1, 1, 1) < 0.2, blur, x)
    x = x + torch.randn(x.shape, device=dev, generator=gen) * U(0, 0.03).view(B, 1, 1, 1)
    eh, ew = (U(0.1, 0.25) * H).long(), (U(0.1, 0.25) * W).long()
    ey, ex = (U(0, 1) * (H - eh)).long(), (U(0, 1) * (W - ew)).long()
    yy = torch.arange(H, device=dev).view(1, H, 1)
    xx = torch.arange(W, device=dev).view(1, 1, W)
    box = ((yy >= ey.view(B, 1, 1)) & (yy < (ey + eh).view(B, 1, 1)) & (xx >= ex.view(B, 1, 1))
           & (xx < (ex + ew).view(B, 1, 1)) & (U(0, 1).view(B, 1, 1) < 0.2)).unsqueeze(1)
    x = torch.where(box, U(0, 1, B, 3, 1, 1).expand_as(x), x)
    return x.clamp(0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--work", default=str(WORK_DIR))
    ap.add_argument("--models-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()

    import torch
    from torch import nn

    t_start = time.time()
    set_seed(a.seed)
    device = "cuda" if a.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and device == "cpu":
        print("WARNING: CUDA requested but not available; training on CPU (slow)")
    work = Path(a.work)
    data = D.load(work)
    imgs = load_images(Path(a.root), data.rel, work)
    n_classes = len(data.glosses)
    tr = np.flatnonzero(data.split == "train")
    va = np.flatnonzero(data.split == "val")
    te = np.flatnonzero(data.split == "test")
    ext = np.flatnonzero(data.split == "external")
    print(f"device={device} train={len(tr)} val={len(va)} test={len(te)} external={len(ext)}")

    model = build(n_classes).to(device)
    head = list(model.backbone.classifier.parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr * 0.3}, {"params": head, "lr": a.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    def to_dev(i: np.ndarray):
        x = torch.from_numpy(np.ascontiguousarray(imgs[np.sort(i)]))
        return x.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)

    def predict_logits(idx: np.ndarray, bs: int = 512) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            for s in range(0, len(idx), bs):
                chunk = np.sort(idx[s:s + bs])
                out.append(model(to_dev(chunk)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, n_classes), np.float32)

    best, best_state, wait, history = float("inf"), None, 0, []
    yva = data.y[va]
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        tot, correct, n, t0 = 0.0, 0, 0, time.time()
        for s in range(0, len(perm), a.batch_size):
            b = np.sort(perm[s:s + a.batch_size])
            if len(b) < 2:
                continue
            x = gpu_augment(to_dev(b), gen)
            y = torch.from_numpy(data.y[b]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss) * len(b)
            correct += int((out.argmax(1) == y).sum())
            n += len(b)
        sched.step()
        lv = predict_logits(va)
        vloss = float(nn.functional.cross_entropy(torch.from_numpy(lv), torch.from_numpy(yva)))
        vacc = float((lv.argmax(1) == yva).mean())
        rec = {"epoch": epoch, "train_loss": round(tot / n, 5), "val_loss": round(vloss, 5),
               "train_accuracy": round(correct / n, 4), "val_accuracy": round(vacc, 4),
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"epoch {epoch:3d}  train_loss {rec['train_loss']:.4f}  train_acc {rec['train_accuracy']:.4f}  "
              f"val_loss {vloss:.4f}  val_acc {vacc:.4f}  ({rec['seconds']}s)", flush=True)
        if vloss < best - 1e-4:
            best, wait = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, work / "cnn_checkpoint.pt")  # resumable checkpoint
        else:
            wait += 1
            if wait >= a.patience:
                print(f"early stopping at epoch {epoch}")
                break
    model.load_state_dict(best_state)  # type: ignore[arg-type]

    lv, lt = predict_logits(va), predict_logits(te)
    T = fit_temperature(lv, yva)
    yte = data.y[te]
    pt = softmax(lt, T)
    report = classification_report(yte, pt.argmax(1), data.glosses)
    m = report["metrics"]
    m["ece_uncalibrated"] = round(expected_calibration_error(softmax(lt, 1.0), yte), 4)
    m["ece_calibrated"] = round(expected_calibration_error(pt, yte), 4)
    m["temperature"] = T
    m["best_val_loss"] = round(best, 5)
    m["end_to_end_accuracy"] = m["accuracy"]  # no landmark detection step: every image is classified
    # same subset the landmark MLP is scored on (complete hand detections) for a like-for-like comparison
    profile = D.hand_profile(data, data.split == "train")
    complete = D.complete_mask(data, profile)[te]
    m["accuracy_on_landmark_complete_subset"] = round(float((pt.argmax(1)[complete] == yte[complete]).mean()), 4)
    external = {"images": int(len(ext))}
    if len(ext):
        pe = softmax(predict_logits(ext), T)
        ye = data.y[ext]
        external["accuracy"] = round(float((pe.argmax(1) == ye).mean()), 4)
        external["per_class"] = {data.glosses[c]: {"images": int((ye == c).sum()),
                                                   "accuracy": round(float((pe.argmax(1)[ye == c] == c).mean()), 4)}
                                 for c in np.unique(ye)}
        external["live_decision_rule"] = selective_report(pe, ye, None)
    live = selective_report(pt, yte, None)

    # ---- export ONNX with parity check ------------------------------------------------------------
    registry = ModelRegistry(Path(a.models_dir))
    version = registry.next_version("image")
    model_id = f"image-v{version:03d}-isl-alnum-mobilenetv3s-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    run = registry.run_dir(model_id)
    run.mkdir(parents=True, exist_ok=False)
    model = model.float().cpu().eval()
    torch.save(model.state_dict(), run / "model.pt")
    dummy = torch.rand(2, 3, IMG, IMG)
    torch.onnx.export(model, (dummy,), str(run / "model.onnx"), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=OPSET,
                      do_constant_folding=True, dynamo=False)
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(str(run / "model.onnx")))
    sess = ort.InferenceSession(str(run / "model.onnx"), providers=["CPUExecutionProvider"])
    probe = torch.from_numpy(np.ascontiguousarray(imgs[np.sort(te[:16])])).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        ref = model(probe).numpy()
    got = sess.run(None, {"image": probe.numpy()})[0]
    parity = float(np.max(np.abs(ref - got)))
    if parity > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: {parity}")
    size = (run / "model.onnx").stat().st_size

    def bench(fn, runs=200):
        for _ in range(20):
            fn()
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            t.append((time.perf_counter() - t0) * 1000)
        return {"mean": round(float(np.mean(t)), 3), "p50": round(float(np.median(t)), 3),
                "p95": round(float(np.percentile(t, 95)), 3), "runs": runs}

    one = probe[:1].numpy()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess2 = ort.InferenceSession(str(run / "model.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    latency = bench(lambda: sess2.run(None, {"image": one})) | {"provider": "CPUExecutionProvider (2 threads)"}
    gpu_latency = None
    if torch.cuda.is_available():
        gm = model.to("cuda").eval()
        xb = probe[:1].cuda()

        def g():
            with torch.no_grad():
                gm(xb)
            torch.cuda.synchronize()

        gpu_latency = bench(g) | {"device": torch.cuda.get_device_name(0), "runtime": "PyTorch CUDA fp32, batch 1"}
    meta = {"model_id": model_id, "kind": "image", "version": version, "labels": data.glosses, "temperature": T,
            "architecture": "MobileNetV3-Small (ImageNet-1k pretrained, fine-tuned)", "input": "float RGB (B,3,128,128) "
            "in [0,1]; letterboxed to square; resized to 224 and ImageNet-normalised inside the graph",
            "parameters": int(sum(p.numel() for p in model.parameters())), "seed": a.seed, "device": device,
            "params": {k: v for k, v in vars(a).items() if k not in ("root", "work", "models_dir")},
            "onnx": {"opset": OPSET, "parity_max_abs_diff": parity, "size_bytes": size},
            "deployable": False, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "torch_version": torch.__version__}
    (run / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    split_info = json.loads((work / "split.json").read_text(encoding="utf-8"))
    evaluation = {
        "model_id": model_id, "kind": "image", "dataset_version": "isl-images", "generated_at": meta["created_at"],
        "split": {"method": split_info["method"], "counts": split_info["counts"], "signer_independent": False},
        "metrics": m, "per_class": report["per_class"], "confusion_matrix": report["confusion_matrix"],
        "model_size_bytes": size, "latency_ms": latency, "gpu_latency_ms": gpu_latency,
        "live_decision_rule": {"without_ood_gate": live}, "external_domain_shift": external,
        "warnings": ["Comparison-only: not deployable into SIGNOVA (the browser sends landmarks, not images).",
                     "NOT signer-independent; see split.signer_independent."],
        "training_history": history, "training_seconds": round(time.time() - t_start, 1),
    }
    (run / "evaluation.json").write_text(json.dumps(evaluation, indent=1), encoding="utf-8")
    print(json.dumps({"model_id": model_id, "metrics": m, "external": {k: v for k, v in external.items()
                                                                        if k != "per_class"}, "live": live,
                      "latency_ms": latency, "gpu_latency_ms": gpu_latency, "onnx_parity": parity}, indent=1))
    if not a.no_register:
        registry.register(model_id, "image", version, {
            "dataset_version": "isl-images", "labels": data.glosses, "onnx_size_bytes": size,
            "latency_ms_mean": latency["mean"], "temperature": T,
            "metrics": {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "macro_precision": m["macro_precision"],
                        "macro_recall": m["macro_recall"], "signer_independent": False,
                        "test_samples": m["test_samples"]}})
        print(f"registered comparison-only model {model_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
