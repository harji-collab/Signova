"""Pipeline for a user-supplied ISL alphabet/number IMAGE dataset (one folder per class).

    analyze.py   integrity, duplicates, near-duplicates, distribution, background/diversity report
    groups.py    near-duplicate-aware grouping + leakage-safe train/val/test split
    extract.py   MediaPipe hand-landmark extraction with an on-disk cache
    labels.py    folder name <-> SIGNOVA gloss mapping (A-Z -> "A".."Z", 1-9 -> "NUM_1".."NUM_9")

All generated artifacts go to data/isl_images/ (git-ignored). Raw images are never copied.
"""
