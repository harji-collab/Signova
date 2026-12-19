"""Train the static-gesture MLP.

    .venv\Scripts\python -m ml.training.train_static [--dataset-version new|latest|vNNNN] [--epochs 60] [--seed 42]

Exit codes: 0 = candidate registered, 2 = insufficient/invalid data (nothing registered), 1 = error.
"""
from ml.training.trainer import main

if __name__ == "__main__":
    raise SystemExit(main("static"))
