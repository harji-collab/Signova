"""Small filesystem helpers shared by the ML package and the backend."""
from __future__ import annotations

import os
import time


def replace_with_retry(src: str | os.PathLike, dst: str | os.PathLike,
                       attempts: int = 20, delay_s: float = 0.025) -> None:
    """``os.replace`` that tolerates a concurrent reader on Windows.

    On Windows, replacing a file fails with ``PermissionError`` while another
    process has it open (e.g. the API reading ``progress.json`` or
    ``registry.json`` while the training CLI writes it). Readers hold the file
    only for milliseconds, so retrying briefly succeeds. If the file is still
    locked after ``attempts`` tries, the temporary file is removed and the error
    is re-raised so callers can decide whether the write was essential.
    """
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                try:
                    os.remove(src)
                except OSError:
                    pass
                raise
            time.sleep(delay_s * (1 + i))


def write_json_atomic(path: str | os.PathLike, obj, indent: int | None = None, essential: bool = True) -> bool:
    """Write JSON via temp file + replace so readers never see a half-written file.

    Returns False (instead of raising) when ``essential`` is False and a reader kept the
    file locked; progress files use this so a slow reader cannot fail a long job.
    """
    import json
    import tempfile
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, ensure_ascii=False)
    try:
        replace_with_retry(tmp, p)
    except PermissionError:
        if essential:
            raise
        return False
    return True
