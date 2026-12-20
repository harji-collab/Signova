"""Phase 1 - dataset analysis for a folder-per-class ISL image dataset.

Reads EVERY image and records, per image:
  integrity (decodes fully?), format, size, mode, md5 (exact duplicates), 64-bit difference hash
  (dHash, near duplicates), a 16x16 grayscale thumbnail (clustering), brightness, contrast,
  sharpness (variance of Laplacian), border colour (background), foreground fraction.

Then computes exact-duplicate groups, near-duplicate statistics (all-pairs Hamming distances,
chunked), cross-class conflicts, class distribution and background diversity.

    .venv\\Scripts\\python -m ml.datasets.isl_images.analyze --root "C:\\Users\\harji\\Downloads\\isl dataset\\Indian"

Outputs (git-ignored): data/isl_images/index.npz, data/isl_images/analysis.json
The human-readable report is written by `report.py` after grouping and extraction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .labels import WORK_DIR, folder_to_gloss

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THUMB = 16
_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def _dhash(gray: np.ndarray) -> int:
    from PIL import Image

    small = np.asarray(Image.fromarray(gray).resize((9, 8), Image.BILINEAR), np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _analyze_one(path: str) -> dict:
    from PIL import Image

    rec: dict = {"path": path, "ok": False, "error": None}
    try:
        data = Path(path).read_bytes()
        rec["bytes"] = len(data)
        rec["md5"] = hashlib.md5(data).hexdigest()
        import io

        with Image.open(io.BytesIO(data)) as im:
            im.verify()  # structural check
        with Image.open(io.BytesIO(data)) as im:
            rec["format"] = im.format
            rec["mode"] = im.mode
            rec["w"], rec["h"] = im.size
            rgb = np.asarray(im.convert("RGB"))  # full decode (truncated files raise here)
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
        rec["dhash"] = _dhash(gray.astype(np.uint8))
        rec["thumb"] = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((THUMB, THUMB), Image.BILINEAR),
                                  np.uint8).flatten().tolist()
        rec["brightness"] = float(gray.mean())
        rec["contrast"] = float(gray.std())
        lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
        rec["sharpness"] = float(lap.var())
        b = 6
        border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                                 rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
        rec["border_rgb"] = border.mean(axis=0).round(2).tolist()
        bg = np.median(border, axis=0)
        diff = np.abs(rgb.astype(np.int16) - bg[None, None, :]).max(axis=2)
        rec["foreground_frac"] = float((diff > 40).mean())
        rec["ok"] = True
    except Exception as exc:  # corrupted / unreadable
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def scan(root: Path) -> tuple[list[dict], dict]:
    classes, unexpected = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        g = folder_to_gloss(d.name)
        (classes if g else unexpected).append((d.name, g))
    stray_files = [p.name for p in root.iterdir() if p.is_file()]
    items, non_images = [], []
    for name, gloss in classes:
        for f in sorted((root / name).iterdir(), key=lambda p: p.name):
            if f.is_dir():
                non_images.append(str(f.relative_to(root)))
            elif f.suffix.lower() in IMAGE_EXTS:
                items.append({"path": str(f), "rel": f"{name}/{f.name}", "folder": name, "gloss": gloss})
            else:
                non_images.append(str(f.relative_to(root)))
    meta = {"unexpected_folders": [n for n, _ in unexpected], "stray_files_in_root": stray_files,
            "non_image_files": non_images[:200], "non_image_count": len(non_images)}
    return items, meta


def hamming_stats(hashes: np.ndarray, labels: np.ndarray, chunk: int = 384) -> dict:
    """All-pairs dHash Hamming distances (exact, chunked). Returns per-image nearest-neighbour
    distances within / across class and near-duplicate pair lists."""
    n = hashes.shape[0]
    hb = hashes.view(np.uint8).reshape(n, 8)
    nn_same = np.full(n, 64, np.uint8)
    nn_other = np.full(n, 64, np.uint8)
    nn_other_idx = np.full(n, -1, np.int64)
    cnt_same_le4 = np.zeros(n, np.int32)
    cross_pairs: list[tuple[int, int, int]] = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        x = np.bitwise_xor(hb[s:e, None, :], hb[None, :, :])        # (c, n, 8)
        d = _POP[x].sum(axis=2, dtype=np.uint8)                     # (c, n)
        rows = np.arange(s, e)
        d[rows - s, rows] = 255
        same = labels[s:e, None] == labels[None, :]
        ds = np.where(same, d, 255)
        do = np.where(same, 255, d)
        nn_same[s:e] = ds.min(axis=1)
        nn_other[s:e] = do.min(axis=1)
        nn_other_idx[s:e] = do.argmin(axis=1)
        cnt_same_le4[s:e] = (ds <= 4).sum(axis=1)
        ci, cj = np.nonzero(do <= 2)
        for i, j in zip(ci + s, cj):
            if i < j:
                cross_pairs.append((int(i), int(j), int(d[i - s, j])))
    return {"nn_same": nn_same, "nn_other": nn_other, "nn_other_idx": nn_other_idx,
            "cnt_same_le4": cnt_same_le4, "cross_pairs": cross_pairs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset folder containing one sub-folder per class")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=str(WORK_DIR))
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items, meta = scan(root)
    print(f"{len(items)} image files in {len(set(i['folder'] for i in items))} class folders")
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_analyze_one, [i["path"] for i in items], chunksize=64))
    for it, r in zip(items, recs):
        it.update({k: v for k, v in r.items() if k != "path"})
    ok = [i for i in items if i["ok"]]
    bad = [{"rel": i["rel"], "error": i["error"]} for i in items if not i["ok"]]
    print(f"decoded {len(ok)} / {len(items)} in {time.time() - t0:.1f}s; corrupted: {len(bad)}")

    glosses = sorted(set(i["gloss"] for i in ok), key=lambda g: (g.startswith("NUM_"), g))
    gidx = {g: k for k, g in enumerate(glosses)}
    labels = np.array([gidx[i["gloss"]] for i in ok], np.int32)
    hashes = np.array([i["dhash"] for i in ok], np.uint64)
    thumbs = np.array([i["thumb"] for i in ok], np.uint8)

    # exact duplicates
    by_md5: dict[str, list[int]] = {}
    for k, i in enumerate(ok):
        by_md5.setdefault(i["md5"], []).append(k)
    dup_groups = [v for v in by_md5.values() if len(v) > 1]
    exact_cross = [v for v in dup_groups if len({labels[k] for k in v}) > 1]

    t1 = time.time()
    hs = hamming_stats(hashes, labels)
    print(f"all-pairs near-duplicate scan: {time.time() - t1:.1f}s")

    np.savez_compressed(
        out / "index.npz",
        rel=np.array([i["rel"] for i in ok]), label=labels, glosses=np.array(glosses),
        md5=np.array([i["md5"] for i in ok]), dhash=hashes, thumb=thumbs,
        brightness=np.array([i["brightness"] for i in ok], np.float32),
        contrast=np.array([i["contrast"] for i in ok], np.float32),
        sharpness=np.array([i["sharpness"] for i in ok], np.float32),
        border_rgb=np.array([i["border_rgb"] for i in ok], np.float32),
        foreground_frac=np.array([i["foreground_frac"] for i in ok], np.float32),
        nn_same=hs["nn_same"], nn_other=hs["nn_other"], nn_other_idx=hs["nn_other_idx"],
        cnt_same_le4=hs["cnt_same_le4"],
    )

    def pct(a, q):
        return {str(x): round(float(np.percentile(a, x)), 2) for x in q}

    sizes = {}
    for i in ok:
        sizes[f"{i['w']}x{i['h']} {i['mode']} {i['format']}"] = sizes.get(f"{i['w']}x{i['h']} {i['mode']} {i['format']}", 0) + 1
    per_class = {g: int((labels == gidx[g]).sum()) for g in glosses}
    counts = np.array(list(per_class.values()))
    br = np.array([i["border_rgb"] for i in ok], np.float32)
    analysis = {
        "root": str(root),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files_found": len(items),
        "decoded_ok": len(ok),
        "corrupted": bad,
        "folders": meta,
        "label_mapping": {i["folder"]: i["gloss"] for i in ok},
        "formats": sizes,
        "class_counts": per_class,
        "class_balance": {"min": int(counts.min()), "max": int(counts.max()), "mean": round(float(counts.mean()), 1),
                          "imbalance_ratio": round(float(counts.max() / counts.min()), 3)},
        "exact_duplicates": {
            "groups": len(dup_groups),
            "redundant_files": int(sum(len(v) - 1 for v in dup_groups)),
            "cross_class_groups": [[ok[k]["rel"] for k in v] for v in exact_cross][:50],
            "examples": [[ok[k]["rel"] for k in v] for v in dup_groups[:10]],
        },
        "near_duplicates": {
            "method": "64-bit dHash, exact all-pairs Hamming distance",
            "nn_distance_within_class_percentiles": pct(hs["nn_same"], [1, 5, 25, 50, 75, 95, 99]),
            "nn_distance_other_class_percentiles": pct(hs["nn_other"], [1, 5, 25, 50, 75, 95, 99]),
            "images_with_within_class_neighbour_le_2": int((hs["nn_same"] <= 2).sum()),
            "images_with_within_class_neighbour_le_4": int((hs["nn_same"] <= 4).sum()),
            "images_with_within_class_neighbour_le_8": int((hs["nn_same"] <= 8).sum()),
            "mean_within_class_neighbours_le_4": round(float(hs["cnt_same_le4"].mean()), 2),
            "cross_class_pairs_le_2": len(hs["cross_pairs"]),
            "cross_class_examples": [[ok[i]["rel"], ok[j]["rel"], d] for i, j, d in hs["cross_pairs"][:30]],
        },
        "image_quality": {
            "brightness": pct([i["brightness"] for i in ok], [1, 50, 99]),
            "contrast": pct([i["contrast"] for i in ok], [1, 50, 99]),
            "sharpness_laplacian_var": pct([i["sharpness"] for i in ok], [1, 5, 50, 99]),
            "foreground_fraction": pct([i["foreground_frac"] for i in ok], [1, 50, 99]),
        },
        "background": {
            "border_rgb_mean": br.mean(axis=0).round(2).tolist(),
            "border_rgb_std": br.std(axis=0).round(2).tolist(),
            "border_luma_percentiles": pct(br @ np.array([0.299, 0.587, 0.114], np.float32), [1, 50, 99]),
            "dark_border_fraction": round(float(((br @ np.array([0.299, 0.587, 0.114])) < 60).mean()), 4),
        },
        "timing_s": round(time.time() - t0, 1),
    }
    (out / "analysis.json").write_text(json.dumps(analysis, indent=1), encoding="utf-8")
    print(json.dumps({k: analysis[k] for k in ("decoded_ok", "class_balance", "exact_duplicates", "near_duplicates")},
                     indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
