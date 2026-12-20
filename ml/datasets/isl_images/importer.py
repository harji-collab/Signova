"""Bulk import of a folder-per-class sign image dataset (landmarks only, images never copied).

    <root>/<class folder>/*.jpg                       one folder per sign
    <root>/<class folder>/<signer id>/*.jpg           optional: signer sub-folders
    <root>/signers.csv  (columns: path,signer)        optional: signer per image (path relative to root)

Pipeline (each phase reported in <work>/progress.json, used by the Training Studio):

  1. discover   class folders -> Sign Dictionary glosses (explicit mapping, letters/digits ->
                FS_x / NUM_d, gloss name, English word or synonym; "_NONE" = reserved non-sign
                class). Unmapped folders are reported and skipped, never guessed.
  2. analyze    every image fully decoded (ml.datasets.isl_images.analyze._analyze_one):
                corrupt / truncated / tiny images are REJECTED; exact duplicates inside a class
                are dropped (kept once); identical images under two different signs are a label
                conflict and are rejected from both.
  3. extract    MediaPipe Hand Landmarker (IMAGE mode, up to 2 hands, the browser's model file),
                via ml.datasets.isl_images.extract. Results are cached by file md5 + settings and
                reused across imports. Images without a detected hand are REPORTED (kept out of
                training, counted as errors in end-to-end accuracy).
  4. split      leakage-safe split (ml.datasets.isl_images.splitting): signer hold-out when
                signer metadata exists, otherwise frame blocks or near-duplicate clusters.
  5. report     import_report.json (per class), rejected.csv (every rejected / failed image).

Output files in <work> use the same format as the original ISL alphabet pipeline, so
`python -m ml.training.train_isl_landmarks --work <work>` trains on them unchanged.

    .venv\\Scripts\\python -m ml.datasets.isl_images.importer --root "C:\\path\\to\\dataset" --name "my signs"
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.fsutil import write_json_atomic
from ml.vocabulary import GLOSS_RE, NONE_LABEL, Vocabulary, VocabularyEntry, char_of

from . import analyze, extract
from .labels import IMPORTS_DIR, WORK_DIR, folder_to_gloss
from .splitting import STRATEGIES, make_image_split

ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXTS = analyze.IMAGE_EXTS
MIN_SIDE = 32
DATASET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")
SIGNER_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
REJECTED_FIELDS = ["path", "folder", "gloss", "category", "reason"]
# rejected = never used; flagged = kept for honest end-to-end evaluation but not for training
REJECT_CATEGORIES = {"not_image": "rejected", "too_deep": "rejected", "invalid_image": "rejected",
                     "too_small": "rejected", "duplicate": "rejected", "label_conflict": "rejected",
                     "extraction_error": "flagged", "no_hand": "flagged", "incomplete": "flagged"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_dataset_id(name: str | None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "images").lower()).strip("-")[:24].strip("-") or "images"
    return f"{slug}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"


# ---- 1. discovery + Sign Dictionary mapping ----------------------------------------------------
def discover(root: Path) -> dict:
    """Class folders with image counts (direct files + one level of signer sub-folders)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {root}")
    classes, stray = [], []
    for d in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if d.name.startswith("."):
            continue
        if not d.is_dir():
            stray.append(d.name)
            continue
        n_img = n_other = 0
        signer_dirs = []
        for f in os.scandir(d):
            if f.is_dir():
                k = sum(1 for g in os.scandir(f.path) if g.is_file() and Path(g.name).suffix.lower() in IMAGE_EXTS)
                if k:
                    signer_dirs.append(f.name)
                    n_img += k
            elif Path(f.name).suffix.lower() in IMAGE_EXTS:
                n_img += 1
            else:
                n_other += 1
        classes.append({"folder": d.name, "images": n_img, "non_image_files": n_other, "signer_dirs": signer_dirs})
    return {"root": str(root), "classes": classes, "stray_files_in_root": stray}


def normalise_gloss(name: str) -> str | None:
    g = re.sub(r"[^A-Z0-9]+", "_", name.strip().upper()).strip("_")
    return g if GLOSS_RE.match(g) else None


def _key(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", text.strip().lower())


def resolve_classes(folders: list[dict], vocab: Vocabulary, mapping: dict[str, str] | None = None,
                    add_missing: bool = False) -> list[dict]:
    """Map every class folder to a Sign Dictionary gloss (see module docstring for the order).

    With add_missing=True, folders without an entry get a NEW, UNVALIDATED entry: it must be
    validated in the Sign Dictionary before it can be trained or recognized (strict mode).
    """
    mapping = {k: v for k, v in (mapping or {}).items()}
    by_text: dict[str, str] = {}
    for e in vocab.entries():
        for t in [e.english, *e.english_synonyms]:
            by_text.setdefault(_key(t), e.gloss)
    out = []
    for f in folders:
        name = f["folder"]
        rec = {**f, "gloss": None, "english": None, "mapping_source": None, "usable": False,
               "added_to_dictionary": False, "reason": ""}
        gloss, how = None, None
        if name in mapping:
            gloss, how = mapping[name].strip().upper(), "explicit"
            if gloss != NONE_LABEL and not GLOSS_RE.match(gloss):
                rec["reason"] = f"explicit mapping '{mapping[name]}' is not a valid gloss id"
                out.append(rec)
                continue
        elif name.strip().lower() in ("_none", "none_sign", "nonsign", "non-sign"):
            gloss, how = NONE_LABEL, "reserved non-sign class"
        elif folder_to_gloss(name):
            gloss, how = folder_to_gloss(name), "letter/number"
        elif normalise_gloss(name) and vocab.get(normalise_gloss(name)):
            gloss, how = normalise_gloss(name), "gloss"
        elif _key(name) in by_text:
            gloss, how = by_text[_key(name)], "english"
        elif normalise_gloss(name):
            gloss, how = normalise_gloss(name), "new"
        if gloss is None:
            rec["reason"] = "folder name cannot be turned into a gloss id; give an explicit mapping"
            out.append(rec)
            continue
        if gloss != NONE_LABEL and vocab.get(gloss) is None:
            if not add_missing:
                rec["reason"] = (f"'{gloss}' is not in the Sign Dictionary; add it there (or import with "
                                 "add_missing_signs) or map the folder to an existing gloss")
                rec["suggested_gloss"] = gloss
                out.append(rec)
                continue
            ch = char_of(gloss)
            vocab.add_entry(VocabularyEntry(
                gloss=gloss, english=ch or name.strip(),
                category=("number" if ch.isdigit() else "fingerspelling") if ch else "imported",
                english_synonyms=([f"number {ch}"] if ch.isdigit() else [f"letter {ch}"]) if ch else []))
            rec["added_to_dictionary"] = True
        entry = vocab.get(gloss)
        rec.update(gloss=gloss, mapping_source=how if how != "new" else "new dictionary entry",
                   english=entry.english if entry else "(no sign)", usable=vocab.is_usable(gloss))
        if not rec["usable"]:
            status = entry.validation.status if entry else "missing"
            rec["reason"] = (f"'{gloss}' is {status} in the Sign Dictionary: validate it before training "
                             "(strict vocabulary mode)")
        out.append(rec)
    return out


def scan_images(root: Path, classes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Image list for mapped classes (+ signer ids) and skipped non-image files."""
    root = Path(root)
    signers: dict[str, str] = {}
    meta = next((root / n for n in ("signers.csv", "metadata.csv") if (root / n).exists()), None)
    if meta is not None:
        with open(meta, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                path = (row.get("path") or row.get("file") or "").replace("\\", "/").strip()
                s = (row.get("signer") or row.get("signer_id") or "").strip()
                if path and s:
                    signers[path] = s
    items, skipped = [], []
    for c in classes:
        if not c.get("gloss"):
            continue
        base = root / c["folder"]
        for f in sorted(base.rglob("*"), key=lambda p: str(p).lower()):
            if not f.is_file():
                continue
            rel = f.relative_to(root).as_posix()
            depth = rel.count("/")
            if f.suffix.lower() not in IMAGE_EXTS:
                skipped.append(_rej(rel, c, "not_image", "not an image file"))
                continue
            if depth > 2:
                skipped.append(_rej(rel, c, "too_deep", "nested more than one sub-folder deep "
                                                         "(expected class/[signer/]image)"))
                continue
            signer = signers.get(rel, rel.split("/")[1] if depth == 2 else "")
            if signer and not SIGNER_RE.match(signer):
                signer = re.sub(r"[^A-Za-z0-9_.-]", "_", signer)[:64]
            items.append({"rel": rel, "path": str(f), "folder": c["folder"], "gloss": c["gloss"], "signer": signer})
    return items, skipped


def _rej(rel: str, item: dict, category: str, reason: str) -> dict:
    return {"path": rel, "folder": item["folder"], "gloss": item.get("gloss") or "", "category": category,
            "reason": reason}


# ---- progress ----------------------------------------------------------------------------------
class ImportProgress:
    def __init__(self, path: Path):
        self.path = path
        self.state = {"phase": "queued", "message": "", "done": 0, "total": 0, "updated_at": _now()}
        self._last = 0.0

    def update(self, force: bool = True, **kw) -> None:
        self.state.update(kw)
        self.state["updated_at"] = _now()
        now = time.monotonic()
        if force or now - self._last > 0.5:
            self._last = now
            write_json_atomic(self.path, self.state, essential=False)
        if kw.get("message") and force:
            print(f"[{self.state['phase']}] {kw['message']}", flush=True)


# ---- 2/3. analysis + extraction -----------------------------------------------------------------
def _pool_map(fn, paths: list[str], workers: int, prog: ImportProgress, phase: str, initializer=None,
              initargs=(), chunksize: int = 16) -> list[dict]:
    out: list[dict] = []
    prog.update(phase=phase, done=0, total=len(paths))
    if not paths:
        return out
    if workers <= 1:  # in-process (small imports, debugging, tests)
        if initializer is not None:
            initializer(*initargs)
        for p in paths:
            out.append(fn(p))
            prog.update(force=False, done=len(out))
        prog.update(done=len(out))
        return out
    with ProcessPoolExecutor(workers, initializer=initializer, initargs=initargs) as ex:
        for r in ex.map(fn, paths, chunksize=chunksize):
            out.append(r)
            prog.update(force=False, done=len(out))
    prog.update(done=len(out))
    return out


def _cached_landmarks(cache_dirs: list[Path], key: str) -> dict[str, tuple[Path, int]]:
    """md5 -> (cache file, row) from earlier imports extracted with identical settings."""
    found: dict[str, tuple[Path, int]] = {}
    files: list[Path] = []
    for d in cache_dirs:
        d = Path(d)
        if (d / extract.CACHE_NAME).exists():
            files.append(d / extract.CACHE_NAME)
        if d.is_dir():
            files.extend(sorted(d.glob(f"*/{extract.CACHE_NAME}")))
    for p in files:
        try:
            with np.load(p, allow_pickle=False) as z:
                if str(z["settings_key"]) != key:
                    continue
                for i, m in enumerate(z["md5"]):
                    found.setdefault(str(m), (p, i))
        except Exception:  # a damaged cache is simply not reused
            continue
    return found


def run(work: Path) -> int:
    work = Path(work)
    req = json.loads((work / "request.json").read_text(encoding="utf-8"))
    prog = ImportProgress(work / "progress.json")
    t0 = time.time()
    try:
        return _run(work, req, prog, t0)
    except Exception as exc:  # every failure is reported, nothing half-written is used
        traceback.print_exc()
        prog.update(phase="failed", message=f"{type(exc).__name__}: {exc}")
        return 1


def _run(work: Path, req: dict, prog: ImportProgress, t0: float) -> int:
    root = Path(req["root"])
    settings = req["settings"]
    workers = int(settings.get("workers") or max(1, (os.cpu_count() or 2) - 2))
    classes = req["classes"]
    prog.update(phase="scanning", message=f"listing images in {root}")
    items, skipped = scan_images(root, classes)
    if not items:
        raise ValueError("no images found in the mapped class folders")
    rejected: list[dict] = list(skipped)

    # ---- integrity ----------------------------------------------------------------------------
    prog.update(phase="analyzing", message=f"checking {len(items)} images (full decode, duplicates)")
    recs = _pool_map(analyze._analyze_one, [i["path"] for i in items], workers, prog, "analyzing", chunksize=64)
    ok = []
    for it, r in zip(items, recs):
        if not r["ok"]:
            rejected.append(_rej(it["rel"], it, "invalid_image", f"invalid image: {r['error']}"))
        elif min(r["w"], r["h"]) < MIN_SIDE:
            rejected.append(_rej(it["rel"], it, "too_small",
                                 f"image too small ({r['w']}x{r['h']}, minimum side {MIN_SIDE}px)"))
        else:
            ok.append({**it, **{k: r[k] for k in ("md5", "dhash", "thumb", "w", "h")}})
    by_md5: dict[str, list[dict]] = {}
    for it in ok:
        by_md5.setdefault(it["md5"], []).append(it)
    keep = []
    for group in by_md5.values():
        glosses = {g["gloss"] for g in group}
        if len(glosses) > 1:
            where = ", ".join(sorted({g["folder"] for g in group}))
            for g in group:
                rejected.append(_rej(g["rel"], g, "label_conflict",
                                     f"label conflict: identical image under different signs ({where})"))
            continue
        group.sort(key=lambda g: g["rel"])
        keep.append(group[0])
        for g in group[1:]:
            rejected.append(_rej(g["rel"], g, "duplicate", f"exact duplicate of {group[0]['rel']} (kept once)"))
    keep.sort(key=lambda g: g["rel"].lower())
    if not keep:
        raise ValueError("no valid images left after integrity checks")

    # ---- landmarks ------------------------------------------------------------------------------
    cfg = extract.default_cfg(int(settings.get("upscale_to", 0)), float(settings.get("min_detection", 0.3)))
    if not Path(cfg["model_path"]).exists():
        raise FileNotFoundError(f"MediaPipe hand model missing: {cfg['model_path']}. "
                                "Run: .venv\\Scripts\\python scripts\\download_assets.py")
    key = extract.settings_key(cfg)
    cached = _cached_landmarks([Path(p) for p in req.get("cache_dirs", [])], key)
    todo = [k for k, it in enumerate(keep) if it["md5"] not in cached]
    prog.update(phase="extracting", message=f"{len(keep)} images: {len(keep) - len(todo)} landmark results reused "
                                            f"from cache, running MediaPipe on {len(todo)}")
    fresh = _pool_map(extract._extract, [keep[k]["path"] for k in todo], workers, prog, "extracting",
                      initializer=extract._init, initargs=(cfg,))
    fresh_by = dict(zip(todo, fresh))
    N = len(keep)
    pts = np.zeros((N, 2, 21, 3), np.float32)
    n_hands = np.zeros(N, np.int8)
    lab = np.full((N, 2), "", dtype="<U5")
    side = np.full((N, 2), "", dtype="<U5")
    score = np.zeros((N, 2), np.float32)
    wh = np.zeros((N, 2), np.int32)
    errors = np.full(N, "", dtype=object)
    open_caches: dict[Path, dict] = {}
    for k, it in enumerate(keep):
        if k in fresh_by:
            r = fresh_by[k]
            pts[k], n_hands[k], lab[k], side[k], score[k] = r["pts"], r["n"], r["label"], r["side"], r["score"]
            wh[k] = (r["w"] or it["w"], r["h"] or it["h"])
            errors[k] = r["error"]
        else:
            p, j = cached[it["md5"]]
            if p not in open_caches:
                with np.load(p, allow_pickle=False) as z:
                    open_caches[p] = {n: z[n] for n in ("pts", "n_hands", "label", "side", "score", "wh")}
            z = open_caches[p]
            pts[k], n_hands[k], lab[k], side[k], score[k], wh[k] = (z["pts"][j], z["n_hands"][j], z["label"][j],
                                                                    z["side"][j], z["score"][j], z["wh"][j])

    # ---- arrays in the original pipeline's format ------------------------------------------------
    glosses = sorted({it["gloss"] for it in keep}, key=lambda g: (g == NONE_LABEL, g.startswith("NUM_"), g))
    gidx = {g: i for i, g in enumerate(glosses)}
    rel = np.array([it["rel"] for it in keep])
    y = np.array([gidx[it["gloss"]] for it in keep], np.int32)
    signer = np.array([it["signer"] for it in keep])
    dhash = np.array([it["dhash"] for it in keep], np.uint64)
    np.savez_compressed(work / "index.npz", rel=rel, label=y, glosses=np.array(glosses),
                        md5=np.array([it["md5"] for it in keep]), dhash=dhash,
                        thumb=np.array([it["thumb"] for it in keep], np.uint8), signer=signer,
                        folder=np.array([it["folder"] for it in keep]))
    np.savez_compressed(work / extract.CACHE_NAME, rel=rel, md5=np.array([it["md5"] for it in keep]), pts=pts,
                        n_hands=n_hands, label=lab, side=side, score=score, wh=wh,
                        settings_key=np.array(key), settings=np.array(json.dumps(cfg)))

    # ---- hand profile, complete detections, split -------------------------------------------------
    prog.update(phase="splitting", message="checking detections and building a leakage-safe split")
    two_rate = {}
    for c, g in enumerate(glosses):
        m = (y == c) & (n_hands > 0)
        two_rate[g] = float((n_hands[m] == 2).mean()) if m.any() else 0.0
    need = np.array([2 if two_rate[g] >= 0.5 else 1 for g in glosses])
    complete = n_hands >= need[y]
    for k, it in enumerate(keep):
        if errors[k]:
            rejected.append(_rej(it["rel"], it, "extraction_error", f"landmark extraction failed: {errors[k]}"))
        elif n_hands[k] == 0:
            rejected.append(_rej(it["rel"], it, "no_hand", "no hand detected by MediaPipe"))
        elif not complete[k]:
            rejected.append(_rej(it["rel"], it, "incomplete", "incomplete detection: 1 of 2 hands for a "
                                                             "two-handed sign"))
    # Every accepted image takes part in the split, including images without a detected hand:
    # training uses only complete detections, but end-to-end test accuracy counts the others as
    # errors, exactly as the live system would fail on them.
    split, split_info = make_image_split(rel, y, signer, dhash, usable=np.ones(N, bool),
                                         strategy=settings.get("split_strategy", "auto"),
                                         seed=int(settings.get("seed", 42)),
                                         thumb=np.array([it["thumb"] for it in keep], np.uint8))
    np.savez_compressed(work / "split.npz", split=split, group=np.full(N, -1, np.int64))
    split_info["per_class"] = {g: {s: int(((y == c) & (split == s) & complete).sum())
                                   for s in ("train", "val", "test", "external")}
                               for c, g in enumerate(glosses)}
    split_info["counts_note"] = "per_class counts only include complete detections (usable for training)"
    write_json_atomic(work / "split.json", split_info, indent=1)

    # ---- report --------------------------------------------------------------------------------------
    prog.update(phase="reporting", message="writing import report")
    reasons_by_gloss: dict[str, dict[str, int]] = {}
    for r in rejected:
        d = reasons_by_gloss.setdefault(r["gloss"], {})
        d[r["category"]] = d.get(r["category"], 0) + 1
    folder_arr = np.array([it["folder"] for it in keep])
    class_rows = []
    for c in classes:
        g = c.get("gloss")
        row = {k: c.get(k) for k in ("folder", "gloss", "english", "mapping_source", "usable",
                                     "added_to_dictionary", "reason", "images", "signer_dirs")}
        if g and g in gidx:
            m = (y == gidx[g]) & (folder_arr == c["folder"])
            row.update({
                "accepted_images": int(m.sum()),
                "hands_detected": int((m & (n_hands > 0)).sum()),
                "no_hand": int((m & (n_hands == 0)).sum()),
                "incomplete": int((m & (n_hands > 0) & ~complete).sum()),
                "complete": int((m & complete).sum()),
                "two_hand_rate": round(two_rate[g], 4),
                "hands": "two" if two_rate[g] >= 0.5 else "one",
                "signers": sorted(set(signer[m].tolist()) - {""}),
                "split": {s: int((m & complete & (split == s)).sum()) for s in ("train", "val", "test", "external")},
            })
        class_rows.append(row)
    det = n_hands > 0
    totals = {
        "files_scanned": len(items) + len(skipped),
        "images": len(items),
        "skipped_files": len(skipped),
        "invalid_images": sum(r["category"] in ("invalid_image", "too_small") for r in rejected),
        "duplicates_removed": sum(r["category"] == "duplicate" for r in rejected),
        "label_conflicts": sum(r["category"] == "label_conflict" for r in rejected),
        "accepted_images": N,
        "hands_detected": int(det.sum()),
        "no_hand_detected": int((~det).sum()),
        "extraction_errors": int(sum(1 for e in errors if e)),
        "incomplete_detections": int((det & ~complete).sum()),
        "usable_for_training": int(complete.sum()),
        "landmarks_reused_from_cache": N - len(todo),
    }
    warnings = []
    if totals["no_hand_detected"]:
        warnings.append(f"{totals['no_hand_detected']} of {N} images ({totals['no_hand_detected'] / N:.1%}) had no "
                        "detectable hand; they are excluded from training and counted as errors in end-to-end accuracy.")
    if not split_info["signer_independent"]:
        warnings.append(split_info["signer_note"])
    unmapped = [c["folder"] for c in classes if not c.get("gloss")]
    if unmapped:
        warnings.append(f"{len(unmapped)} folder(s) skipped because they could not be mapped to the Sign Dictionary: "
                        + ", ".join(unmapped[:20]))
    not_usable = [c["gloss"] for c in classes if c.get("gloss") and not c.get("usable")]
    if not_usable:
        warnings.append(f"{len(not_usable)} sign(s) must be validated in the Sign Dictionary before training: "
                        + ", ".join(not_usable[:20]))
    with open(work / "rejected.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=REJECTED_FIELDS)
        w.writeheader()
        w.writerows(sorted(rejected, key=lambda r: r["path"].lower()))
    report = {
        "dataset_id": req["dataset_id"], "name": req.get("name"), "root": str(root),
        "generated_at": _now(), "seconds": round(time.time() - t0, 1),
        "settings": {**settings, "workers": workers, "extraction": {k: v for k, v in cfg.items() if k != "model_path"},
                     "extraction_settings_key": key},
        "classes": class_rows, "glosses": glosses, "totals": totals,
        "rejected_by_class": reasons_by_gloss,
        "split": {k: v for k, v in split_info.items() if k != "per_class"},
        "warnings": warnings,
    }
    write_json_atomic(work / "import_report.json", report, indent=1)
    prog.update(phase="done", done=N, total=N,
                message=f"imported {N} images of {len(glosses)} signs: {totals['usable_for_training']} usable, "
                        f"{totals['no_hand_detected']} without a hand, {len(rejected)} rejected/flagged files")
    return 0


# ---- request + CLI -------------------------------------------------------------------------------
def prepare(root: Path, vocab: Vocabulary, dataset_id: str, work: Path, name: str | None = None,
            mapping: dict[str, str] | None = None, add_missing: bool = False, settings: dict | None = None,
            cache_dirs: list[Path] | None = None) -> dict:
    """Discover + map classes and write <work>/request.json and manifest.json. Raises ValueError
    when nothing can be imported (no class folder maps to a known sign)."""
    if not DATASET_ID_RE.match(dataset_id):
        raise ValueError("dataset id must be lowercase letters, digits and dashes")
    found = discover(root)
    if not found["classes"]:
        raise ValueError(f"no class sub-folders in {root}; expected <root>/<sign>/<images>")
    classes = resolve_classes(found["classes"], vocab, mapping, add_missing)
    mapped = [c for c in classes if c["gloss"] and c["images"]]
    if not mapped:
        raise ValueError("no class folder could be mapped to a Sign Dictionary sign; see the per-folder reasons")
    settings = {"min_detection": 0.3, "upscale_to": 0, "split_strategy": "auto", "seed": 42, "workers": None,
                **(settings or {})}
    if settings["split_strategy"] not in STRATEGIES:
        raise ValueError(f"split_strategy must be one of {STRATEGIES}")
    work = Path(work)
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"work directory {work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    request = {"dataset_id": dataset_id, "name": name or Path(root).name, "root": str(Path(root).resolve()),
               "classes": classes, "stray_files_in_root": found["stray_files_in_root"], "settings": settings,
               "cache_dirs": [str(p) for p in (cache_dirs or [])], "created_at": _now()}
    write_json_atomic(work / "request.json", request, indent=1)
    write_json_atomic(work / "manifest.json", {"id": dataset_id, "name": request["name"], "root": request["root"],
                                               "created_at": request["created_at"]}, indent=1)
    write_json_atomic(work / "progress.json", {"phase": "queued", "message": "waiting to start", "done": 0,
                                               "total": sum(c["images"] for c in mapped), "updated_at": _now()})
    return request


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="dataset folder with one sub-folder per sign")
    ap.add_argument("--work", help="run an import already prepared by the API (contains request.json)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--dataset-id", default=None)
    ap.add_argument("--images-dir", default=str(IMPORTS_DIR), help="where imported datasets are stored")
    ap.add_argument("--vocabulary", default=str(ROOT / "ml" / "datasets" / "vocabulary.json"))
    ap.add_argument("--map", action="append", default=[], metavar="FOLDER=GLOSS",
                    help="explicit folder -> gloss mapping (repeatable)")
    ap.add_argument("--add-missing-signs", action="store_true",
                    help="add unknown folders to the Sign Dictionary as UNVALIDATED entries")
    ap.add_argument("--min-detection", type=float, default=0.3)
    ap.add_argument("--upscale-to", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--split", choices=STRATEGIES, default="auto")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if a.work:
        return run(Path(a.work))
    if not a.root:
        ap.error("--root is required (or --work for a prepared import)")
    mapping = {}
    for m in a.map:
        if "=" not in m:
            ap.error(f"--map expects FOLDER=GLOSS, got {m!r}")
        k, v = m.split("=", 1)
        mapping[k] = v
    dataset_id = a.dataset_id or new_dataset_id(a.name or Path(a.root).name)
    images_dir = Path(a.images_dir)
    work = images_dir / dataset_id
    try:
        req = prepare(Path(a.root), Vocabulary(Path(a.vocabulary)), dataset_id, work, a.name, mapping,
                      a.add_missing_signs, {"min_detection": a.min_detection, "upscale_to": a.upscale_to,
                                            "split_strategy": a.split, "seed": a.seed, "workers": a.workers},
                      cache_dirs=[images_dir, WORK_DIR])
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for c in req["classes"]:
        status = f"-> {c['gloss']} ({c['mapping_source']})" if c["gloss"] else "SKIPPED"
        print(f"  {c['folder']:<24} {c['images']:>6} images {status}  {c['reason']}")
    code = run(work)
    print(f"dataset id: {dataset_id}\nwork dir:   {work}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
