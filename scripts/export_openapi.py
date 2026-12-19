"""Regenerate docs/openapi.json from the FastAPI app (keeps the API contract machine-readable)."""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SIGNOVA_DATA_DIR", tempfile.mkdtemp())

from backend.app.main import create_app  # noqa: E402

spec = create_app().openapi()
(ROOT / "docs" / "openapi.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
print(f"wrote docs/openapi.json ({len(spec['paths'])} paths)")
