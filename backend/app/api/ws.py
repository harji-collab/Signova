"""WS /ws/recognition - real-time landmark streaming with bounded queues and backpressure."""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from ..services.recognition.engine import RecognitionEngine
from ..services.recognition.session import RecognitionSession

router = APIRouter()
log = logging.getLogger("signova.ws")


@router.websocket("/ws/recognition")
async def ws_recognition(ws: WebSocket):
    svc = ws.app.state.services
    settings = svc.settings
    user_id = ws.query_params.get("user_id", "local")
    if not user_id.replace("_", "").replace("-", "").replace(".", "").isalnum() or len(user_id) > 64:
        await ws.close(code=4400, reason="invalid user_id")
        return
    try:
        aspect = float(ws.query_params.get("aspect", settings.camera_aspect))
        if not 0.2 < aspect < 5.0:
            raise ValueError
    except ValueError:
        await ws.close(code=4400, reason="invalid aspect (camera width/height)")
        return
    await ws.accept()

    profile = await asyncio.to_thread(svc.users.get_or_create, user_id)
    calib = profile.calibration or {}
    engine = RecognitionEngine(
        svc.engine_config, svc.models.get("static"), svc.models.get("dynamic"), svc.vocabulary.is_usable,
        dominant_hand=profile.dominant_hand, rest_zone_y=calib.get("rest_zone_y"),
        threshold_offset=profile.threshold_offset, camera_aspect=aspect,
    )
    session = RecognitionSession(engine, user_id, svc.vocabulary.is_usable, svc.models.info(),
                                 settings.status_interval_ms, speech_for=svc.vocabulary.speech_for,
                                 auto_speak=ws.query_params.get("speak") == "1",
                                 speech_repeat_ms=settings.speech_repeat_ms)
    send_lock = asyncio.Lock()
    closed = asyncio.Event()

    async def send(msg: dict) -> None:
        if closed.is_set() or ws.client_state != WebSocketState.CONNECTED:
            return
        async with send_lock:
            try:
                await ws.send_json(msg)
            except (RuntimeError, WebSocketDisconnect):
                closed.set()

    async def close(code: int, reason: str) -> None:
        await send({"type": "closing", "code": code, "reason": reason})
        closed.set()
        try:
            await ws.close(code=code, reason=reason)
        except RuntimeError:
            pass

    await svc.sessions.register(session.id, close)
    queue: asyncio.Queue = asyncio.Queue(maxsize=max(1, settings.frame_queue_size))

    async def consumer() -> None:
        while not closed.is_set():
            raw = await queue.get()
            if raw is None:
                return
            try:
                msgs = await asyncio.to_thread(session.on_frame, raw)
            except Exception as exc:  # never let one bad frame kill the session
                log.exception("frame processing failed")
                msgs = [{"type": "error", "code": "PROCESSING_ERROR", "message": type(exc).__name__}]
            for m in msgs:
                await send(m)

    task = asyncio.create_task(consumer())
    await send(session.state_message())
    if not any(v.get("state") == "deployed" for v in session.model_info.values()):
        await send({"type": "notice", "code": "MODEL_UNTRAINED",
                    "message": "No gesture model is deployed. Hand tracking works, but no signs will be "
                               "recognized until you train and deploy a model (see GET /api/models)."})
    try:
        while not closed.is_set():
            text = await ws.receive_text()
            if len(text) > settings.max_frame_bytes:
                await send({"type": "error", "code": "PAYLOAD_TOO_LARGE",
                            "message": f"message exceeds {settings.max_frame_bytes} bytes"})
                continue
            try:
                msg = json.loads(text)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                await send({"type": "error", "code": "INVALID_JSON", "message": "messages must be JSON objects"})
                continue
            if msg.get("type") == "frame":
                frame = msg.get("frame")
                if not isinstance(frame, dict):
                    await send({"type": "error", "code": "INVALID_FRAME", "message": "frame must be an object"})
                    continue
                if queue.full():  # backpressure: drop the OLDEST frame, keep latency bounded
                    try:
                        queue.get_nowait()
                        session.frames_dropped += 1
                    except asyncio.QueueEmpty:
                        pass
                queue.put_nowait(frame)
            else:
                for m in await asyncio.to_thread(session.on_control, msg):
                    await send(m)
    except WebSocketDisconnect:
        pass
    except RuntimeError:
        pass  # socket closed by supersede
    finally:
        closed.set()
        try:
            queue.put_nowait(None)
        except asyncio.QueueFull:
            task.cancel()
        try:
            await asyncio.wait_for(task, timeout=2)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
        await svc.sessions.unregister(session.id)
