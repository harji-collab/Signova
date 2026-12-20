"""Leakage-safe train / validation / test splits for imported image datasets.

Strategy (``auto`` picks the first that applies):

  signer_holdout  every image has a signer id (signer sub-folders or signers.csv) and there
                  are >= 3 signers: whole signers are held out for validation / test using
                  SIGNOVA's existing signer-independent splitter (ml/preprocessing/splits.py).
                  This is the only strategy that measures generalisation to NEW PEOPLE.
  frame_blocks    file names are video-frame numbers (0.jpg, 1.jpg, ...): contiguous blocks
                  with guard bands, the existing rule in groups.py. Files with other names
                  (different source) become an external test set.
  near_duplicate_groups
                  otherwise: images of a class are clustered by perceptual hash (64-bit dHash,
                  Hamming distance <= 4, transitive) and whole clusters are assigned to splits,
                  so near-identical photos never straddle train and test.

Leakage is then MEASURED, never assumed: for every test image the Hamming distance to the
closest TRAINING image of the same class, compared with a naive random split of the same images.
"""
from __future__ import annotations

import numpy as np

from ml.preprocessing.splits import make_split as signer_split

from .groups import make_split as block_split
from .groups import nearest_train_distance, source_and_frame

NEAR_DUPLICATE_HAMMING = 4
FRACTIONS = (0.70, 0.15, 0.15)
STRATEGIES = ("auto", "signer", "sequence", "group")
_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def _bytes(dhash: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(dhash, np.uint64)).view(np.uint8).reshape(-1, 8)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two sets of 64-bit hashes given as (n, 8) uint8."""
    return _POP[np.bitwise_xor(a[:, None, :], b[None, :, :])].sum(axis=2, dtype=np.int32)


def nearest_distance(dhash: np.ndarray, label: np.ndarray, query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """For each query index: min Hamming distance to a ref image of the same class (64 if none)."""
    hb = _bytes(dhash)
    out = np.full(len(query), 64, np.int32)
    pos = {int(q): k for k, q in enumerate(query)}
    for c in np.unique(label[query]):
        q = query[label[query] == c]
        r = ref[label[ref] == c]
        if len(r) == 0:
            continue
        for s in range(0, len(q), 512):
            qq = q[s:s + 512]
            d = hamming(hb[qq], hb[r]).min(axis=1)
            for i, v in zip(qq, d):
                out[pos[int(i)]] = v
    return out


def is_frame_sequence(rel: np.ndarray, label: np.ndarray, min_share: float = 0.5) -> bool:
    """True when, in every class, most file names are plain frame numbers (flat class/N.ext)."""
    for c in np.unique(label):
        names = rel[label == c]
        main = sum(1 for r in names if r.count("/") == 1 and source_and_frame(r)[0] == "main")
        if main < max(10, min_share * len(names)):
            return False
    return True


def near_duplicate_groups(dhash: np.ndarray, label: np.ndarray, max_dist: int = NEAR_DUPLICATE_HAMMING) -> np.ndarray:
    """Group id per image: connected components of 'Hamming <= max_dist' within each class."""
    hb = _bytes(dhash)
    n = len(label)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for c in np.unique(label):
        idx = np.flatnonzero(label == c)
        for s in range(0, len(idx), 512):
            rows = idx[s:s + 512]
            d = hamming(hb[rows], hb[idx])
            ii, jj = np.nonzero(d <= max_dist)
            for a, b in zip(rows[ii], idx[jj]):
                if a < b:
                    ra, rb = find(int(a)), find(int(b))
                    if ra != rb:
                        parent[rb] = ra
    roots = np.array([find(i) for i in range(n)])
    _, gid = np.unique(roots, return_inverse=True)
    return gid


def group_split(groups: np.ndarray, label: np.ndarray, seed: int, fractions=FRACTIONS) -> np.ndarray:
    """Assign whole groups to splits per class, filling test then val by image count."""
    rng = np.random.default_rng(seed)
    split = np.full(len(label), "train", dtype="<U8")
    for c in np.unique(label):
        idx = np.flatnonzero(label == c)
        gs = np.unique(groups[idx])
        if len(gs) < 3:
            continue  # cannot hold anything out without splitting a near-duplicate cluster
        rng.shuffle(gs)
        sizes = {int(g): int((groups[idx] == g).sum()) for g in gs}
        n = len(idx)
        targets = (("test", fractions[2] * n), ("val", fractions[1] * n))
        k = 0
        for name, target in targets:
            got = 0
            while k < len(gs) - 1 and (got == 0 or got + sizes[int(gs[k])] / 2 <= target):
                split[idx[groups[idx] == gs[k]]] = name
                got += sizes[int(gs[k])]
                k += 1
    return split


def _pct(x, digits: int = 3) -> dict:
    return {str(q): round(float(np.percentile(x, q)), digits) for q in (1, 5, 25, 50, 75, 95)}


def consecutive_frame_threshold(rel: np.ndarray, label: np.ndarray, thumb: np.ndarray) -> float | None:
    """99th percentile of the 16x16-thumbnail difference between consecutive video frames: what
    'as similar as the next frame of the same recording' means in this dataset."""
    diffs = []
    for c in np.unique(label):
        idx = [i for i in np.flatnonzero(label == c) if source_and_frame(rel[i])[0] == "main"]
        idx = np.array(sorted(idx, key=lambda i: source_and_frame(rel[i])[1]))
        if len(idx) > 1:
            t = thumb[idx].astype(np.float32)
            diffs.append(np.abs(t[1:] - t[:-1]).mean(axis=1))
    return float(np.percentile(np.concatenate(diffs), 99)) if diffs else None


def leakage_check(dhash: np.ndarray, label: np.ndarray, split: np.ndarray, seed: int,
                  rel: np.ndarray | None = None, thumb: np.ndarray | None = None) -> dict:
    """Primary metric: 'as similar as consecutive video frames' (thumbnail difference, calibrated on
    the data) for frame sequences, else perceptual-hash near-duplicates. Both are reported when
    available; each against a naive random split of the same images."""
    tr, te = np.flatnonzero(split == "train"), np.flatnonzero(split == "test")
    if len(te) == 0 or len(tr) == 0:
        return {"note": "no test or training images; leakage not measurable"}
    rng = np.random.default_rng(seed)
    pool = rng.permutation(np.flatnonzero(np.isin(split, ["train", "val", "test"])))
    r_te, r_tr = np.sort(pool[:len(te)]), np.sort(pool[len(te):len(te) + len(tr)])
    d = nearest_distance(dhash, label, te, tr)
    dr = nearest_distance(dhash, label, r_te, r_tr)
    phash = {
        "definition": f"near-duplicate = 64-bit dHash Hamming distance <= {NEAR_DUPLICATE_HAMMING} to a TRAINING "
                      "image of the same class",
        "test_near_duplicate_of_train_fraction": round(float((d <= NEAR_DUPLICATE_HAMMING).mean()), 4),
        "random_split_baseline_fraction": round(float((dr <= NEAR_DUPLICATE_HAMMING).mean()), 4),
        "test_to_train_nn_percentiles": _pct(d, 0),
        "random_split_nn_percentiles": _pct(dr, 0),
    }
    tau = consecutive_frame_threshold(rel, label, thumb) if rel is not None and thumb is not None else None
    if tau is None:
        return phash
    t = nearest_train_distance(thumb, label, te, tr)
    tr_ = nearest_train_distance(thumb, label, r_te, r_tr)
    return {
        "definition": f"near-identical = 16x16 thumbnail mean abs. difference <= {tau:.3f} to a TRAINING image of the "
                      "same class (99th percentile of the difference between consecutive video frames)",
        "near_identical_threshold": round(tau, 3),
        "test_near_duplicate_of_train_fraction": round(float((t <= tau).mean()), 4),
        "random_split_baseline_fraction": round(float((tr_ <= tau).mean()), 4),
        "test_to_train_nn_percentiles": _pct(t),
        "random_split_nn_percentiles": _pct(tr_),
        "perceptual_hash": phash,
    }


def make_image_split(rel: np.ndarray, label: np.ndarray, signer: np.ndarray, dhash: np.ndarray,
                     usable: np.ndarray, strategy: str = "auto", seed: int = 42, block: int = 200,
                     guard: int = 20, thumb: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Split the `usable` rows; other rows get "excluded". Returns (split[N], summary)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown split strategy {strategy!r}; use one of {STRATEGIES}")
    N = len(label)
    split = np.full(N, "excluded", dtype="<U8")
    rows = np.flatnonzero(usable)
    if len(rows) == 0:
        return split, {"strategy": "none", "method": "no usable images", "signer_independent": False,
                       "counts": {}, "leakage_check": {}}
    lab, rel_u, sig = label[rows], rel[rows], signer[rows]
    info: dict = {"signer_independent": False}
    reasons: list[str] = []
    done = False

    signers = sorted(set(sig.tolist()) - {""})
    if strategy in ("auto", "signer"):
        if (sig != "").all() and len(signers) >= 3:
            sp = signer_split(lab, sig, seed=seed, val_frac=FRACTIONS[1], test_frac=FRACTIONS[2])
            if sp.signer_independent:
                sub = np.full(len(rows), "train", dtype="<U8")
                sub[sp.val], sub[sp.test] = "val", "test"
                split[rows] = sub
                info.update(strategy="signer_holdout", signer_independent=True, signers=sp.signers,
                            method=f"whole signers held out (seed {seed}): test={sp.signers['test']}, "
                                   f"val={sp.signers['val']}")
                done = True
            else:
                reasons.append("signer hold-out impossible: some sign is performed only by held-out signers")
        else:
            reasons.append(f"signer metadata missing or fewer than 3 signers ({len(signers)} found)")
        if strategy == "signer" and not done:
            raise ValueError("; ".join(reasons))

    if not done and strategy in ("auto", "sequence"):
        if is_frame_sequence(rel_u, lab):
            # >= ~6 blocks per class so every class gets train, val and test blocks
            # (1200 frames/class -> the original 200-frame blocks with 20-frame guards)
            fewest = min(sum(1 for r in rel_u[lab == c] if source_and_frame(r)[0] == "main") for c in np.unique(lab))
            blk = int(max(12, min(block, fewest // 6)))
            grd = int(max(2, min(guard, blk // 10)))
            sub, _ = block_split(rel_u, lab, block=blk, guard=grd, seed=seed, fractions=FRACTIONS)
            missing = [int(c) for c in np.unique(lab) if not ((sub == "train") & (lab == c)).any()]
            if not missing:
                split[rows] = sub
                info.update(strategy="frame_blocks", block=blk, guard=grd,
                            method=f"contiguous {blk}-frame blocks per class, {grd}-frame guard bands, seed {seed}; "
                                   "files not named as frame numbers held out as an external test set")
                done = True
            elif strategy == "sequence":
                raise ValueError("frame-block split leaves some classes without training images")
            else:
                reasons.append("too few frames per class for a frame-block split")
        elif strategy == "sequence":
            raise ValueError("file names are not frame numbers (expected class/0.jpg, class/1.jpg, ...)")
        else:
            reasons.append("file names are not video-frame numbers")

    if not done:
        groups = near_duplicate_groups(dhash[rows], lab)
        split[rows] = group_split(groups, lab, seed)
        info.update(strategy="near_duplicate_groups", near_duplicate_clusters=int(groups.max() + 1),
                    method=f"near-duplicate clusters (dHash Hamming <= {NEAR_DUPLICATE_HAMMING}) assigned whole "
                           f"to train/val/test per class, seed {seed}")

    info["fallback_reasons"] = reasons
    info["counts"] = {s: int((split == s).sum()) for s in ("train", "val", "test", "guard", "external", "excluded")}
    seq = info["strategy"] == "frame_blocks"
    info["leakage_check"] = leakage_check(dhash, label, split, seed, rel if seq else None, thumb if seq else None)
    if not info["signer_independent"]:
        info["signer_note"] = ("No usable signer metadata: test images may show the same people as training, so "
                               "test accuracy measures unseen images of known signers, NOT new signers. Put each "
                               "signer's images in their own sub-folder (class/<signer>/image.jpg) or add "
                               "signers.csv (path,signer) to get a signer-independent evaluation.")
    return split, info


EXTERNAL_PARTS = ("external_dev", "external_sealed")


def external_partition(rel: np.ndarray, label: np.ndarray, split: np.ndarray) -> np.ndarray:
    """Deterministically halve the external (other-source) images into a diagnostic and a sealed part.

    external_dev     may be inspected freely: confusion matrices, failure galleries, root-cause
                     analysis. Training reports it as a domain-shift diagnostic.
    external_sealed  final test only. Never used to choose settings; evaluated by
                     ``ml.evaluation.external_audit --final``, which logs every evaluation.

    Per class and per file-name pattern (e.g. ``001.jpg`` vs ``100 copy.jpg``), files are ordered by
    their number and the first half becomes dev, the second half sealed. These files are usually
    consecutive video frames, so contiguous halves keep near-identical neighbours together (only
    the frames at the boundary are similar). Rows outside the external split get "".
    """
    import re

    out = np.full(len(rel), "", dtype="<U15")
    ext = np.flatnonzero(split == "external")
    groups: dict[tuple[int, str], list[tuple[int, str, int]]] = {}
    for i in ext:
        stem = str(rel[i]).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        m = re.search(r"\d+", stem)
        groups.setdefault((int(label[i]), re.sub(r"\d+", "#", stem)), []).append(
            (int(m.group()) if m else -1, stem, int(i)))
    for members in groups.values():
        members.sort()
        half = (len(members) + 1) // 2
        for k, (_, _, i) in enumerate(members):
            out[i] = EXTERNAL_PARTS[0] if k < half else EXTERNAL_PARTS[1]
    return out
