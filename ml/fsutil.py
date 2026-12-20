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
