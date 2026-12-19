import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import REPO_ROOT
from ml.collection.extractor import DEFAULT_MODEL_DIR, resolve_side

from .synth import hand, pose


def test_resolve_side_prefers_pose_wrists_then_swapped_label():
    p = pose()  # signer's left wrist (15) is on image-right (x=0.66), right wrist (16) on image-left
    near_right_wrist = hand(0.34, 0.74, [0] * 5)
    near_left_wrist = hand(0.66, 0.74, [0] * 5)
    assert resolve_side(near_right_wrist, "Right", p) == "right"
    assert resolve_side(near_left_wrist, "Left", p) == "left"
    # without pose, MediaPipe's label (which assumes a mirrored image) is swapped
    assert resolve_side(near_right_wrist, "Left", None) == "right"
    assert resolve_side(near_right_wrist, "Right", None) == "left"


@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "hand_landmarker.task").exists(),
                    reason="MediaPipe models not downloaded (scripts/download_assets.py)")
def test_python_extractor_runs_and_reports_no_hands_on_blank_image():
    from ml.collection.extractor import PyLandmarkExtractor

    ex = PyLandmarkExtractor()
    try:
        frame = ex.extract(np.zeros((480, 640, 3), np.uint8), 0)
        frame2 = ex.extract(np.full((480, 640, 3), 128, np.uint8), 0)  # same ts -> auto-increment
    finally:
        ex.close()
    assert frame["left_hand"] is None and frame["right_hand"] is None
    assert frame2["t"] > frame["t"]


def test_cli_help_and_validation_gate(tmp_path):
    py = sys.executable
    for mod in ("ml.training.train_static", "ml.training.train_dynamic", "ml.evaluation.evaluate",
                "ml.datasets.dataset_cli", "ml.collection.collect", "ml.preprocessing.preprocess"):
        r = subprocess.run([py, "-m", mod, "--help"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (mod, r.stderr[-500:])
    # collector refuses unvalidated signs before touching the camera
    r = subprocess.run([py, "-m", "ml.collection.collect", "--label", "HELLO", "--kind", "static", "--signer", "s1",
                        "--dataset-dir", str(tmp_path)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "not a validated" in r.stdout


def _sapi_wav(text: str) -> bytes | None:
    if sys.platform != "win32":
        return None
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "t.wav"
        script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.Rate = -1; $s.SetOutputToWaveFile('{wav}'); $s.Speak('{text}'); $s.Dispose()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, timeout=60)
        return wav.read_bytes() if r.returncode == 0 and wav.exists() else None


@pytest.fixture()
def speech_client(settings):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    cached = settings.model_copy(update={"whisper_cache_dir": REPO_ROOT / "data" / "whisper"})
    with TestClient(create_app(cached)) as c:
        yield c


@pytest.mark.network
def test_real_transcription_of_synthesized_speech(speech_client):
    """Downloads the configured Whisper model once into data/whisper (needs internet the first time)."""
    client = speech_client
    wav = _sapi_wav("Hello. Thank you. I need water.")
    if wav is None:
        pytest.skip("Windows SAPI not available to synthesize test speech")
    r = client.post("/api/speech/transcribe", files={"file": ("t.wav", wav, "audio/wav")}, data={"language": "en"})
    assert r.status_code == 200, r.text
    body = r.json()
    text = body["text"].lower()
    assert "thank" in text and "water" in text, body
    assert body["language"] == "en" and body["device"].startswith("cpu")
    silent = np.zeros(16000, np.int16).tobytes()
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(silent)
    r = client.post("/api/speech/transcribe", files={"file": ("s.wav", buf.getvalue(), "audio/wav")})
    assert r.status_code == 200 and r.json()["text"] == "" and r.json()["warnings"]
