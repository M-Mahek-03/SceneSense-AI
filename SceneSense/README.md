# SceneSense AI

Real-time environmental scene understanding system. Analyzes live webcam feeds or uploaded video/images and generates a comprehensive understanding of the surroundings — weather, scene type, objects, crowd density, vegetation coverage, and more.

**No weather APIs. No GPS. No internet during inference. No video stored.**

---

## Project Structure

```
SceneSense/
├── backend/
│   ├── main.py                        # FastAPI app entry point
│   ├── requirements.txt
│   └── app/
│       ├── models/
│       │   ├── yolo_model.py          # YOLOv8 object detection
│       │   ├── clip_model.py          # CLIP zero-shot scene/weather classification
│       │   └── scene_classifier.py   # Religious structures, buildings, road conditions
│       ├── analyzers/
│       │   ├── environment_analyzer.py  # Pixel-based env stats (clouds, greenery, etc.)
│       │   └── description_generator.py # Natural language scene description
│       └── processors/
│           ├── frame_pipeline.py      # Orchestrates all models per frame
│           └── overlay_renderer.py   # OpenCV HUD + bounding box renderer
├── frontend/
│   └── src/
│       ├── App.tsx                    # Split-screen shell
│       ├── hooks/useSceneAnalysis.ts  # Backend connection (WS + REST)
│       └── components/
│           ├── VideoPanel.tsx         # Left: live video display + controls
│           └── AnalysisPanel.tsx      # Right: stats, description, counts
└── scripts/
    ├── download_models.py             # One-time model weight download
    └── test_pipeline.py               # Smoke test without the server
```

---

## Requirements

- Python 3.10+
- Node.js 18+
- GPU recommended (NVIDIA CUDA or Apple MPS). CPU works but is slower.

---

## Installation

### 1. Clone and set up Python environment

```bash
git clone <repo-url>
cd SceneSense

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r backend/requirements.txt
```

> CLIP requires a direct git install:
> ```bash
> pip install git+https://github.com/openai/CLIP.git
> ```

### 2. Download model weights

```bash
# Download YOLOv8 nano (fastest) + CLIP ViT-B/32
python scripts/download_models.py

# For better accuracy, use a larger YOLO model:
python scripts/download_models.py --model yolov8s
```

Models are cached automatically:
- YOLO: `~/.cache/ultralytics/` 
- CLIP: `~/.cache/clip/`

### 3. Install frontend dependencies

```bash
cd frontend
npm install
```

---

## Running

### Start the backend

```bash
# From SceneSense/backend/
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Environment variables (optional):

| Variable            | Default        | Description                        |
|---------------------|----------------|------------------------------------|
| `SCENESENSE_DEVICE` | `auto`         | `auto`, `cuda`, `mps`, or `cpu`    |
| `YOLO_MODEL_PATH`   | `yolov8n.pt`   | YOLO model ID or path to .pt file  |
| `CORS_ORIGINS`      | `http://localhost:3000` | Comma-separated allowed origins |

### Start the frontend

```bash
# From SceneSense/frontend/
npm run dev
```

Open **http://localhost:3000**

---

## API Reference

| Method | Endpoint                   | Description                                      |
|--------|----------------------------|--------------------------------------------------|
| GET    | `/api/v1/health`           | Liveness check                                   |
| POST   | `/api/v1/analyze/frame`    | Analyze a single image (JPEG/PNG)                |
| POST   | `/api/v1/analyze/video`    | Analyze uploaded video, returns NDJSON stream    |
| GET    | `/api/v1/stream/webcam`    | MJPEG stream from server webcam with overlay     |
| WS     | `/api/v1/ws/webcam`        | WebSocket — JSON analysis + rendered frame       |

Interactive docs: **http://localhost:8000/docs**

---

## Testing the pipeline without the server

```bash
# Synthetic test frame
python scripts/test_pipeline.py

# With a real image
python scripts/test_pipeline.py --image /path/to/image.jpg
```

---

## What it detects and estimates

### Object Detection (YOLO)
People, cars, trucks, buses, bikes, trains, boats, airplanes, birds, cats, dogs, horses, cows, traffic lights, signboards, and 80+ COCO classes.

### Scene Classification (CLIP — zero-shot)
- Scene type: urban, suburban, rural, forest, mountain, coastal, desert, indoor, farm, industrial
- Weather: clear, partly cloudy, overcast, rainy, foggy, snowy, stormy, hazy
- Time of day: daytime, sunset, sunrise, nighttime, dusk
- Lighting: bright sunlight, diffused, low light, artificial, backlit

### Specialist Classification (CLIP)
- Religious structures: mosque, Hindu temple, church, gurudwara, pagoda, shrine
- Building type: residential, commercial, industrial, historical, under construction
- Natural features: mountains, rivers/lakes, sea/beach, forest, grassland, desert, snow
- Road condition: dry, wet, flooded, under construction

### Environment Analysis (pixel-based, no APIs)
- Cloud coverage % (sky region HSV analysis)
- Sky color estimation
- Greenery percentage (vegetation HSV mask)
- Rain likelihood (derived from cloud coverage + sky tone)
- Visibility level (contrast + Laplacian variance)
- Brightness level
- Dominant color palette
- Urban/crowd/traffic density (from detection counts)
- Construction activity detection

---

## Performance Notes

| Hardware           | Approx. FPS  |
|--------------------|--------------|
| NVIDIA GPU (CUDA)  | 20–30 FPS    |
| Apple M-series MPS | 10–18 FPS    |
| CPU only           | 2–5 FPS      |

CLIP runs every 5 frames by default to reduce compute load. Tune `CLIP_EVERY_N_FRAMES` in `frame_pipeline.py`.

---

## Upgrading to YOLOv11

```bash
pip install ultralytics --upgrade
```

Then set:
```bash
export YOLO_MODEL_PATH=yolo11n.pt
```

or pass `--model yolo11n` to the download script.

---

## Privacy

- No video or frames are written to disk during analysis.
- No data is sent to external services.
- WebSocket sessions are stateless — no memory between frames.
