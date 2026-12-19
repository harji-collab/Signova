import json

import httpx
import pytest

from backend.app.services.assets import AssetService
from backend.app.services.language import LanguageService
from integrations.ollama.client import OllamaClient

from .conftest import validate
from .synth import empty_frames, static_frames


def test_health_and_status_untrained(client):
    assert client.get("/api/health").json()["status"] == "ok"
    s = client.get("/api/system/status").json()
    comps = s["components"]
    assert comps["static_model"]["state"] == "untrained" and comps["static_model"]["setup_steps"]
    assert comps["llm"]["state"] == "unavailable" and comps["llm"]["setup_steps"]
    assert comps["vocabulary"]["state"] == "untrained"  # nothing validated yet
    assert any("does not translate unrestricted" in x for x in s["limitations"])


def test_error_envelope(client):
    r = client.get("/api/does-not-exist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "NOT_FOUND"
    r = client.post("/api/recognition/predict", json={"frames": []})
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR"


def test_vocabulary_validation_gate(client):
    v = client.get("/api/vocabulary").json()
    assert v["strict_mode"] and all(not e["usable"] for e in v["entries"])
    # validation requires provenance
    r = client.post("/api/vocabulary/HELLO/validation", json={"status": "validated"})
    assert r.status_code == 422
    validate(client, "HELLO")
    e = next(e for e in client.get("/api/vocabulary").json()["entries"] if e["gloss"] == "HELLO")
    assert e["usable"] and e["validation"]["validated_by"] == "test-suite"
    assert client.post("/api/vocabulary/NOPE/validation", json={"status": "rejected"}).status_code == 404


def test_samples_crud_and_readiness(client):
    frames = static_frames("A", 12)
    r = client.post("/api/datasets/samples", json={"label": "HELLO", "kind": "static", "signer_id": "s01",
                                                   "frames": frames})
    assert r.status_code == 422 and r.json()["error"]["code"] == "SIGN_NOT_VALIDATED"
    validate(client, "HELLO")
    r = client.post("/api/datasets/samples", json={"label": "HELLO", "kind": "static", "signer_id": "s01",
                                                   "frames": frames})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    r = client.post("/api/datasets/samples", json={"label": "_NONE", "kind": "static", "signer_id": "s01",
                                                   "frames": empty_frames(10)})
    assert r.status_code == 201  # rest class may have no hands
    r = client.post("/api/datasets/samples", json={"label": "HELLO", "kind": "static", "signer_id": "s01",
                                                   "frames": empty_frames(10)})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_SAMPLE"
    detail = client.get(f"/api/datasets/samples/{sid}").json()
    assert len(detail["frames"]) == 12 and detail["frames"][0]["right_hand"] is not None
    stats = client.get("/api/datasets/statistics").json()
    assert stats["labels"]["HELLO"]["static"] == 1
    assert not stats["readiness"]["static"]["ready"]
    assert any("signer" in w for w in stats["warnings"])
    r = client.post("/api/training/start", json={"kind": "static"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "DATASET_NOT_READY"
    assert client.delete(f"/api/datasets/samples/{sid}").status_code == 200
    assert client.delete(f"/api/datasets/samples/{sid}").status_code == 404


def test_predict_and_models_untrained(client):
    r = client.post("/api/recognition/predict", json={"frames": static_frames("A", 10)})
    assert r.status_code == 200 and r.json()["status"] == "model_unavailable"
    r = client.post("/api/recognition/predict", json={"frames": empty_frames(5)})
    assert r.json()["status"] == "no_hands"
    m = client.get("/api/models").json()
    assert m["static"]["state"] == "untrained" and m["static"]["setup_steps"] and m["versions"] == []
    r = client.get("/api/evaluation/metrics?kind=static")
    assert r.status_code == 404 and r.json()["error"]["code"] == "MODEL_UNTRAINED"


def test_websocket_untrained_tracking(client):
    with client.websocket_connect("/ws/recognition") as ws:
        first = ws.receive_json()
        assert first["type"] == "session"
        assert ws.receive_json()["code"] == "MODEL_UNTRAINED"
        for f in static_frames("A", 3):
            ws.send_text(json.dumps({"type": "frame", "frame": f}))
        got = ws.receive_json()
        assert got["type"] == "status" and got["status"]["hands"] == ["right"]
        ws.send_text(json.dumps({"type": "ping", "t": 5}))
        while True:
            m = ws.receive_json()
            if m["type"] == "pong":
                break
        ws.send_text("not json")
        while True:
            m = ws.receive_json()
            if m["type"] == "error":
                assert m["code"] == "INVALID_JSON"
                break


def test_websocket_single_session_superseded(client):
    with client.websocket_connect("/ws/recognition") as ws1:
        ws1.receive_json()
        with client.websocket_connect("/ws/recognition") as ws2:
            assert ws2.receive_json()["type"] == "session"
            msg = ws1.receive_json()
            while msg["type"] not in ("closing",):
                msg = ws1.receive_json()
            assert msg["code"] == 4001


def test_translation_rule_based(client):
    validate(client, "HELLO", "THANK_YOU", "WATER", "I")
    r = client.post("/api/translation/text-to-gloss", json={"text": "Hello, thank you! I want water and pizza"})
    body = r.json()
    assert body["gloss_sequence"] == ["HELLO", "THANK_YOU", "I", "WATER"]
    kinds = {t["source_text"]: t["kind"] for t in body["tokens"]}
    assert kinds["pizza"] == "text_fallback" and kinds["want"] == "text_fallback"
    assert body["playback"]["has_fallbacks"]
    assert all(i["kind"] == "text_fallback" and i["notice"] for i in body["playback"]["items"])  # no assets
    r = client.post("/api/translation/gloss-to-text", json={"glosses": ["HELLO", "WATER"], "use_llm": True})
    g = r.json()
    assert g["method"] == "rule_based" and g["text"] == "Hello water." and g["confirmed_glosses"] == ["HELLO", "WATER"]
    assert any("LLM unavailable" in w for w in g["warnings"])
    r = client.post("/api/translation/text-to-gloss", json={"text": "வணக்கம் நண்பர்கள்", "source_language": "ta"})
    assert r.json()["gloss_sequence"] == ["HELLO"]  # FRIEND not validated -> fallback
    r = client.post("/api/translation/gloss-to-text", json={"glosses": ["HELLO"], "target_language": "ta",
                                                            "use_llm": False})
    assert r.json()["text"] == "வணக்கம்."


def _mock_ollama(content: dict | str, status: int = 200) -> OllamaClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        body = json.loads(request.content)
        assert body["stream"] is False and isinstance(body["format"], dict)  # structured output requested
        c = content if isinstance(content, str) else json.dumps(content)
        return httpx.Response(status, json={"message": {"role": "assistant", "content": c}})

    return OllamaClient("http://ollama.test", "qwen2.5:3b", transport=httpx.MockTransport(handler))


@pytest.fixture()
def lang_factory(client):
    svc = client.app.state.services
    validate(client, "HELLO", "WATER", "I", "HELP")

    def make(content, status=200):
        return LanguageService(svc.vocabulary, svc.assets, _mock_ollama(content, status), llm_enabled=True)
    return make


@pytest.mark.anyio
async def test_llm_gloss_to_text_accepts_faithful_output(lang_factory):
    svc = lang_factory({"sentence": "I need water.", "confidence": "high", "added_words": ["need"],
                        "gloss_alignment": [{"gloss": "I", "rendered_as": "I"},
                                            {"gloss": "WATER", "rendered_as": "water"}]})
    out = await svc.gloss_to_text(["I", "WATER"], "en", True)
    assert out["method"] == "llm" and out["text"] == "I need water." and out["is_inferred"]
    assert out["confirmed_glosses"] == ["I", "WATER"] and out["literal_text"] == "I water."


@pytest.mark.anyio
async def test_llm_gloss_to_text_rejects_hallucination_and_dropped_gloss(lang_factory):
    added_fact = lang_factory({"sentence": "I want cold water from the kitchen.", "confidence": "high",
                               "added_words": ["want"],
                               "gloss_alignment": [{"gloss": "I", "rendered_as": "I"},
                                                   {"gloss": "WATER", "rendered_as": "water"}]})
    out = await added_fact.gloss_to_text(["I", "WATER"], "en", True)
    assert out["method"] == "rule_based" and out["text"] == "I water."
    assert any("rejected" in w for w in out["warnings"])
    dropped = lang_factory({"sentence": "Water.", "confidence": "high", "added_words": [],
                            "gloss_alignment": [{"gloss": "WATER", "rendered_as": "Water"}]})
    out = await dropped.gloss_to_text(["I", "WATER"], "en", True)
    assert out["method"] == "rule_based"
    garbage = lang_factory("this is not json")
    out = await garbage.gloss_to_text(["I", "WATER"], "en", True)
    assert out["method"] == "rule_based" and any("LLM unavailable" in w for w in out["warnings"])


@pytest.mark.anyio
async def test_llm_text_to_gloss_filters_invented_glosses(lang_factory):
    svc = lang_factory({"items": [{"source_text": "help", "gloss": "HELP"},
                                  {"source_text": "pizza", "gloss": "PIZZA"},
                                  {"source_text": "water", "gloss": "WATER"}]})
    out = await svc.text_to_gloss("help pizza water", "en", True)
    assert out["method"] == "llm" and out["gloss_sequence"] == ["HELP", "WATER"]
    assert out["unsupported_words"] == ["pizza"] and any("PIZZA" in w for w in out["warnings"])


def test_feedback_consent_and_review(client):
    validate(client, "HELLO", "YES")
    frames = static_frames("A", 12)
    r = client.post("/api/feedback", json={"kind": "gesture_label", "predicted": "YES", "corrected": "HELLO",
                                           "frames": frames, "sample_kind": "static", "consent_training": False})
    assert r.status_code == 201 and not r.json()["has_landmarks"]
    r = client.post("/api/feedback", json={"kind": "gesture_label", "predicted": "YES", "corrected": "HELLO",
                                           "frames": frames, "sample_kind": "static", "consent_training": True})
    fid = r.json()["id"]
    assert r.json()["has_landmarks"] and r.json()["status"] == "pending"
    assert client.get("/api/datasets/statistics").json()["total_samples"] == 0  # not auto-added
    r = client.post(f"/api/feedback/{fid}/review", json={"decision": "approve"})
    assert r.json()["status"] == "approved" and r.json()["resulting_sample_id"]
    assert client.get("/api/datasets/statistics").json()["labels"]["HELLO"]["static"] == 1
    assert client.post(f"/api/feedback/{fid}/review", json={"decision": "approve"}).status_code == 409
    r = client.post("/api/feedback", json={"kind": "language", "corrected": "Hello, yes!",
                                           "context": {"glosses": ["HELLO", "YES"], "target_language": "en"},
                                           "consent_adaptation": True})
    client.post(f"/api/feedback/{r.json()['id']}/review", json={"decision": "approve"})
    assert client.get("/api/adaptation/examples").json()["counts"]["consented_corrections"] == 1


def test_adaptation_disabled_and_export(client):
    validate(client, "HELLO", "YES")
    st = client.get("/api/adaptation/status").json()
    assert st["state"] == "disabled" and st["setup_steps"]
    assert any(c["name"] == "landmark_gesture_classifier_training" and not c["supported"] for c in st["capabilities"])
    for text, split in (("Hello!", "train"), ("hello!", "train"), ("Yes.", "heldout")):
        client.post("/api/adaptation/examples", json={"gloss_sequence": ["HELLO"] if "ello" in text else ["YES"],
                                                      "text": text, "split": split})
    ex = client.post("/api/adaptation/datasets/export").json()
    assert ex["train"] == 1 and ex["heldout"] == 1  # "hello!" deduplicated (normalized)
    r = client.post("/api/adaptation/datasets/upload", json={"confirm_external_upload": True})
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REQUIRED"
    client.put("/api/users/local", json={"consent_external_upload": True})
    r = client.post("/api/adaptation/datasets/upload", json={"confirm_external_upload": True})
    assert r.status_code == 503 and r.json()["error"]["code"] == "ADAPTION_NOT_CONFIGURED"


def test_users_calibration_and_privacy(client):
    p = client.put("/api/users/local", json={"dominant_hand": "left", "threshold_offset": 0.05}).json()
    assert p["dominant_hand"] == "left" and not p["consent_training_samples"]
    frames = [dict(f, right_hand=f["right_hand"]) for f in static_frames("A", 20, cy=0.85)]
    c = client.post("/api/users/local/calibration", json={"frames": frames}).json()["calibration"]
    assert c["rest_zone_y"] is not None and c["rest_zone_y"] < 0.85
    summary = client.get("/api/privacy/summary").json()
    assert summary["stores_camera_frames"] is False and summary["stores_audio"] is False
    r = client.post("/api/privacy/delete", json={"scope": "all"})
    assert r.status_code == 422  # confirmation required
    r = client.post("/api/privacy/delete", json={"scope": "all", "confirm": "DELETE"})
    assert r.status_code == 200
    assert client.get("/api/users/local").json()["dominant_hand"] == "right"  # profile reset


def test_sign_assets_upload_validation_and_playback(client, settings):
    validate(client, "HELLO")
    r = client.post("/api/sign-assets", data={"gloss": "HELLO", "source": "self-recorded", "license": "CC-BY-4.0"},
                    files={"file": ("hello.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "UNSUPPORTED_MEDIA"
    r = client.post("/api/sign-assets", data={"gloss": "HELLO", "source": "self-recorded", "license": "CC-BY-4.0"},
                    files={"file": ("hello.webm", b"\x1aE\xdf\xa3fakewebm", "video/webm")})
    assert r.status_code == 201
    a = r.json()
    assert a["validation_status"] == "pending"
    plan = client.post("/api/translation/text-to-gloss", json={"text": "hello"}).json()["playback"]
    assert plan["items"][0]["kind"] == "text_fallback"  # pending assets are never played as signs
    client.post(f"/api/sign-assets/{a['id']}/validation", json={"status": "validated", "validated_by": "tester"})
    plan = client.post("/api/translation/text-to-gloss", json={"text": "hello"}).json()["playback"]
    assert plan["items"][0]["kind"] == "sign" and plan["items"][0]["asset_url"].startswith("/media/signs/uploads/")
    assert client.get(plan["items"][0]["asset_url"]).status_code == 200


def test_speech_rejects_invalid_audio(client):
    r = client.post("/api/speech/transcribe", files={"file": ("a.wav", b"not audio", "audio/wav")},
                    data={"language": "en"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_AUDIO"
    r = client.post("/api/speech/transcribe", files={"file": ("a.wav", b"", "audio/wav")})
    assert r.json()["error"]["code"] == "INVALID_AUDIO"
    r = client.post("/api/speech/synthesize", json={"text": "hi"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "TTS_DISABLED"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_root_points_to_docs_instead_of_404(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["links"]["api_docs"] == "/docs"
    assert client.get("/favicon.ico").status_code == 204
    assert "/" not in client.get("/openapi.json").json()["paths"]  # not part of the API contract
