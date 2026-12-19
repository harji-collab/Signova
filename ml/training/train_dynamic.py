"""Train the dynamic-gesture GRU.

    .venv\Scripts\python -m ml.training.train_dynamic [--dataset-version new|latest|vNNNN] [--epochs 60] [--seed 42]

Exit codes: 0 = candidate registered, 2 = insufficient/invalid data (nothing registered), 1 = error.
"""
from ml.training.trainer import main

if __name__ == "__main__":
    raise SystemExit(main("dynamic"))
