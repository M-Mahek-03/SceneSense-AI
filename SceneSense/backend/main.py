"""
SceneSense AI — FastAPI application entry point.

Usage (HTTP — dev without SSL):
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Usage (HTTPS — required when frontend is served over HTTPS):
    uvicorn main:app --host 0.0.0.0 --port 8000 --ssl-certfile cert.pem --ssl-keyfile key.pem --reload
"""
import logging
import os
import ssl
from contextlib import asynccontextmanager

# Patch SSL early so YOLO / CLIP model downloads succeed on macOS
# (Python 3.13 on macOS ships without the system CA bundle linked)
try:
    import certifi
    ssl._create_default_https_context = lambda: ssl.create_default_context(
        cafile=certifi.where()
    )
except Exception:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import init_pipeline, router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Configuration from environment variables
# ------------------------------------------------------------------
DEVICE = os.getenv("SCENESENSE_DEVICE", "auto")          # auto | cuda | mps | cpu
YOLO_MODEL = os.getenv("YOLO_MODEL_PATH", "yolov8s-seg.pt")
CORS_ORIGINS = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,https://localhost:3000,http://10.169.83.178:3000,https://10.169.83.178:3000"
).split(",")


# ------------------------------------------------------------------
# Lifespan: load models on startup
# ------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting SceneSense AI | device={DEVICE} | yolo={YOLO_MODEL}")
    init_pipeline(device=DEVICE, yolo_model_path=YOLO_MODEL)
    yield
    logger.info("SceneSense AI shutting down.")


# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------
app = FastAPI(
    title="SceneSense AI",
    description="Real-time environmental scene understanding system.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # LAN access — not exposed to internet
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "app": "SceneSense AI",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
