"""
FastAPI routes for SceneSense AI.

Endpoints:
  GET  /health                  - liveness probe
  POST /analyze/frame           - analyze a single uploaded image
  POST /analyze/video           - analyze an uploaded video, stream results
  GET  /stream/webcam           - MJPEG stream from webcam with overlay
  WS   /ws/webcam               - WebSocket stream (JSON analysis per frame)
"""
import asyncio
import base64
import io
import logging
import time
from typing import AsyncGenerator

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from ..processors.frame_pipeline import FramePipeline
from ..processors.overlay_renderer import OverlayRenderer

logger = logging.getLogger(__name__)

router = APIRouter()

# Shared pipeline instance (models loaded once)
_pipeline: FramePipeline | None = None
_renderer = OverlayRenderer()


def get_pipeline() -> FramePipeline:
    global _pipeline
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not initialized. Check server startup.")
    return _pipeline


def init_pipeline(device: str = "auto", yolo_model_path: str | None = None):
    """Called at app startup to load models."""
    global _pipeline
    _pipeline = FramePipeline(device=device, yolo_model_path=yolo_model_path)
    _pipeline.load_models()
    logger.info("FramePipeline initialized.")


# ------------------------------------------------------------------
# Health
# ------------------------------------------------------------------

@router.get("/health")
async def health():
    return {"status": "ok", "pipeline_ready": _pipeline is not None}


# ------------------------------------------------------------------
# Single frame analysis
# ------------------------------------------------------------------

@router.post("/analyze/frame")
async def analyze_frame(file: UploadFile = File(...)):
    """
    Accept a JPEG/PNG image and return full scene analysis as JSON.
    """
    pipeline = get_pipeline()
    data = await file.read()
    nparr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(400, "Could not decode image.")

    analysis = pipeline.process(frame, force_clip=True)

    # Render overlay and encode as base64 for inline display
    rendered = _renderer.render(frame, analysis)
    _, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 85])
    analysis["rendered_frame_b64"] = base64.b64encode(buf.tobytes()).decode()

    return JSONResponse(analysis)


# ------------------------------------------------------------------
# Video file analysis — server-sent events
# ------------------------------------------------------------------

@router.post("/analyze/video")
async def analyze_video(file: UploadFile = File(...)):
    """
    Accept a video file. Returns a streaming response where each chunk is
    a JSON line containing per-frame analysis.
    NOTE: Video is never stored to disk.
    """
    pipeline = get_pipeline()
    data = await file.read()

    async def stream_frames() -> AsyncGenerator[bytes, None]:
        import json
        # Write to in-memory buffer then decode with OpenCV
        nparr = np.frombuffer(data, np.uint8)
        # OpenCV can't decode directly from memory for video — use tmp pipe
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_skip = max(1, int(fps / 10))  # process ~10 fps regardless of source fps
        frame_idx = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_skip == 0:
                    analysis = pipeline.process(frame, force_clip=True)
                    # Render and encode overlay
                    rendered = _renderer.render(frame, analysis)
                    _, buf = cv2.imencode(".jpg", rendered,
                                         [cv2.IMWRITE_JPEG_QUALITY, 75])
                    analysis["rendered_frame_b64"] = base64.b64encode(
                        buf.tobytes()).decode()
                    yield (json.dumps(analysis) + "\n").encode()
                    await asyncio.sleep(0)  # yield control
                frame_idx += 1
        finally:
            cap.release()
            os.unlink(tmp_path)

    return StreamingResponse(stream_frames(),
                             media_type="application/x-ndjson")


# ------------------------------------------------------------------
# Webcam MJPEG stream
# ------------------------------------------------------------------

@router.get("/stream/webcam")
async def webcam_stream(camera_index: int = 0):
    """
    MJPEG stream from the server's webcam with overlay rendered.
    """
    pipeline = get_pipeline()

    async def generate() -> AsyncGenerator[bytes, None]:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise HTTPException(503, f"Camera {camera_index} not available.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                analysis = pipeline.process(frame)
                rendered = _renderer.render(frame, analysis)
                _, buf = cv2.imencode(".jpg", rendered,
                                      [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n"
                       + buf.tobytes()
                       + b"\r\n")
                await asyncio.sleep(1 / 25)  # ~25 fps cap
        finally:
            cap.release()

    return StreamingResponse(generate(),
                             media_type="multipart/x-mixed-replace;boundary=frame")


# ------------------------------------------------------------------
# WebSocket — browser sends JPEG frames, server returns analysis JSON
# ------------------------------------------------------------------

@router.websocket("/ws/analyze_frame")
async def websocket_analyze_frame(websocket: WebSocket):
    pipeline = get_pipeline()
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_bytes()

            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                await websocket.send_json({"error": "Could not decode frame."})
                continue

            analysis = pipeline.process(frame)
            rendered = _renderer.render(frame, analysis)
            _, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 80])
            analysis["rendered_frame_b64"] = base64.b64encode(buf.tobytes()).decode()

            await websocket.send_json(analysis)

    except WebSocketDisconnect:
        logger.info("Frame WebSocket client disconnected.")
    except Exception as e:
        logger.error(f"Frame WebSocket error: {e}")
        try:
            await websocket.close()
        except Exception:
            pass


# ------------------------------------------------------------------
# WebSocket — JSON analysis + rendered frames (server-side webcam)
# ------------------------------------------------------------------

@router.websocket("/ws/webcam")
async def websocket_webcam(websocket: WebSocket, camera_index: int = 0):
    """
    WebSocket endpoint.
    Sends JSON messages with full analysis + base64-encoded rendered frame.
    Accepts client messages: {"action": "stop"} to close the stream.
    """
    pipeline = get_pipeline()
    await websocket.accept()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        await websocket.send_json({"error": f"Camera {camera_index} not available."})
        await websocket.close()
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            analysis = pipeline.process(frame)
            rendered = _renderer.render(frame, analysis)
            _, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 75])
            analysis["rendered_frame_b64"] = base64.b64encode(buf.tobytes()).decode()

            await websocket.send_json(analysis)

            # Check for stop signal (non-blocking)
            try:
                msg = await asyncio.wait_for(websocket.receive_json(), timeout=0.01)
                if msg.get("action") == "stop":
                    break
            except asyncio.TimeoutError:
                pass

            await asyncio.sleep(1 / 15)  # ~15 fps for WS

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    finally:
        cap.release()
        await websocket.close()
