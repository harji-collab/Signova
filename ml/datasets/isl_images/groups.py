"""Leakage-safe split for video-frame image datasets.

Analysis showed each class's main source is ~1200 consecutive VIDEO FRAMES (file number = time
order; consecutive frames differ ~20x less than random pairs). A random split would put
near-identical neighbouring frames in train and test. Instead:

  * main source (files named 0..N): cut each class timeline into contiguous blocks of
    `block` frames; blocks (not images) are assigned to train / val / test (seeded,
    per class); `guard` frames at every boundary between blocks of different splits are
    EXCLUDED from both sides.
  * secondary sources (other file names / resolutions, e.g. "001.jpg", "100 copy.jpg"):
    different people, backgrounds and cameras -> kept out of training entirely and used as an
    EXTERNAL domain-shift test set.

Leakage is then MEASURED: for every test image, the distance to its nearest training image of the
same class (16x16 thumbnail mean absolute difference), compared with the same statistic for a naive
random split.

    .venv\\Scripts\\python -m ml.datasets.isl_images.groups
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .labels import WORK_DIR

_MAIN = re.compile(r"^(0|[1-9]\d*)$")


def source_and_frame(rel: str) -> tuple[str, int]:
    stem = rel.split("/", 1)[1].rsplit(".", 1)[0]
    if _MAIN.match(stem):
        return "main", int(stem)
    m = re.match(r"^(\d+)", stem)
    return "secondary", int(m.group(1)) if m else -1


def make_split(rel: np.ndarray, label: np.ndarray, block: int = 200, guard: int = 20, seed: int = 42,
               fractions=(0.70, 0.15, 0.15)) -> tuple[np.ndarray, np.ndarray]:
    """Returns (split[N] in {train,val,test,guard,external}, group_id[N])."""
    rng = np.random.default_rng(seed)
    N = len(rel)
    split = np.full(N, "external", dtype="<U8")
    group = np.full(N, -1, np.int64)
    info = [source_and_frame(r) for r in rel]
    gid = 0
    for c in np.unique(label):
        idx = np.array([i for i in np.flatnonzero(label == c) if info[i][0] == "main"])
        order = idx[np.argsort([info[i][1] for i in idx])]
        nb = int(np.ceil(len(order) / block))
        blocks = [order[b * block:(b + 1) * block] for b in range(nb)]
        n_test = max(1, round(nb * fractions[2]))
        n_val = max(1, round(nb * fractions[1]))
        perm = rng.permutation(nb)
        assign = np.array(["train"] * nb, dtype="<U8")
        assign[perm[:n_test]] = "test"
        assign[perm[n_test:n_test + n_val]] = "val"
        for b, members in enumerate(blocks):
            split[members] = assign[b]
            group[members] = gid + b
        # guard bands at boundaries between different splits
        for b in range(nb - 1):
            if assign[b] != assign[b + 1]:
                split[blocks[b][-guard:]] = "guard"
                split[blocks[b + 1][:guard]] = "guard"
        gid += nb
    return split, group


def nearest_train_distance(thumb: np.ndarray, label: np.ndarray, query: np.ndarray, train: np.ndarray) -> np.ndarray:
    t = thumb.astype(np.float32)
    out = np.full(len(query), np.inf, np.float32)
    for c in np.unique(label[query]):
        q = query[label[query] == c]
        tr = train[label[train] == c]
        if len(tr) == 0:
            continue
        for s in range(0, len(q), 256):
            qq = q[s:s + 256]
            d = np.abs(t[qq][:, None, :] - t[tr][None, :, :]).mean(axis=2)
            out[np.searchsorted(query, qq)] = d.min(axis=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=200)
    ap.add_argument("--guard", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work", default=str(WORK_DIR))
    a = ap.parse_args()
    work = Path(a.work)
    z = np.load(work / "index.npz")
    rel, label, glosses, thumb = z["rel"], z["label"], z["glosses"], z["thumb"]
    split, group = make_split(rel, label, a.block, a.guard, a.seed)

    # consecutive-frame difference scale (what "near-identical" means in this dataset)
    cons = []
    for c in np.unique(label):
        idx = [i for i in np.flatnonzero(label == c) if source_and_frame(rel[i])[0] == "main"]
        idx = np.array(sorted(idx, key=lambda i: source_and_frame(rel[i])[1]))
        t = thumb[idx].astype(np.float32)
        cons.append(np.abs(t[1:] - t[:-1]).mean(axis=1))
    cons = np.concatenate(cons)
    near = float(np.percentile(cons, 99))

    tr, te = np.flatnonzero(split == "train"), np.flatnonzero(split == "test")
    d_block = nearest_train_distance(thumb, label, te, tr)
    # naive random split over the same main-source images, for comparison
    rng = np.random.default_rng(a.seed)
    main_idx = np.flatnonzero(split != "external")
    perm = rng.permutation(main_idx)
    n_te = len(te)
    r_te, r_tr = np.sort(perm[:n_te]), np.sort(perm[n_te:n_te + len(tr)])
    d_rand = nearest_train_distance(thumb, label, r_te, r_tr)

    def pct(x):
        return {str(q): round(float(np.percentile(x, q)), 3) for q in (1, 5, 25, 50, 75, 95)}

    counts = {s: int((split == s).sum()) for s in ("train", "val", "test", "guard", "external")}
    per_class = {str(glosses[c]): {s: int(((label == c) & (split == s)).sum())
                                   for s in ("train", "val", "test", "guard", "external")}
                 for c in np.unique(label)}
    summary = {
        "method": f"contiguous {a.block}-frame blocks per class, {a.guard}-frame guard bands, seed {a.seed}; "
                  "secondary sources held out as external test",
        "counts": counts,
        "per_class": per_class,
        "signer_independent": False,
        "signer_note": "The dataset has no signer metadata. Visual inspection indicates the main source is a single "
                       "signer, background and session per class, so held-out test accuracy measures generalisation "
                       "to unseen frames of the same recording, NOT to new signers. The external set (different "
                       "people/backgrounds/cameras, classes C, I, O, V only) is the only cross-domain check.",
        "leakage_check": {
            "near_identical_threshold": round(near, 3),
            "threshold_definition": "99th percentile of consecutive-frame thumbnail difference",
            "block_split_test_to_train_nn_distance": pct(d_block),
            "block_split_fraction_test_near_identical_to_train": round(float((d_block <= near).mean()), 4),
            "random_split_test_to_train_nn_distance": pct(d_rand),
            "random_split_fraction_test_near_identical_to_train": round(float((d_rand <= near).mean()), 4),
        },
    }
    np.savez_compressed(work / "split.npz", split=split, group=group)
    (work / "split.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("counts", "leakage_check")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
