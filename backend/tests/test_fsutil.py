"""replace_with_retry: atomic writes must survive a reader briefly holding the file (Windows)."""
from __future__ import annotations

import sys
import threading

import pytest

from ml.fsutil import replace_with_retry


def test_replace_succeeds_after_reader_releases(tmp_path):
    dst, src = tmp_path / "progress.json", tmp_path / "new.tmp"
    dst.write_text("old", encoding="utf-8")
    src.write_text("new", encoding="utf-8")
    reader = open(dst, encoding="utf-8")  # on Windows this blocks os.replace
    threading.Timer(0.15, reader.close).start()
    replace_with_retry(src, dst)
    assert dst.read_text(encoding="utf-8") == "new" and not src.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="open files only block replace on Windows")
def test_replace_gives_up_and_cleans_temp(tmp_path):
    dst, src = tmp_path / "progress.json", tmp_path / "new.tmp"
    dst.write_text("old", encoding="utf-8")
    src.write_text("new", encoding="utf-8")
    with open(dst, encoding="utf-8"):
        with pytest.raises(PermissionError):
            replace_with_retry(src, dst, attempts=3, delay_s=0.001)
    assert dst.read_text(encoding="utf-8") == "old" and not src.exists()
