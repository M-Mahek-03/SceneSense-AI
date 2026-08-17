# SceneSense AI 🎯

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.3+-61DAFB.svg)](https://reactjs.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Real-time environmental scene understanding system** powered by AI. Analyzes live webcam feeds or uploaded video/images to generate comprehensive environmental insights — weather conditions, scene classification, object detection, crowd density, vegetation coverage, and much more.

> 🌟 **No weather APIs. No GPS. No internet during inference. No video stored.**

---

## 🚀 Features

### 🎯 Object Detection (YOLOv8)
- Detects **80+ object classes** from COCO dataset
- Real-time detection of people, vehicles, animals, and everyday objects
- Segmentation support for precise object boundaries

### 🌤️ Scene Classification (CLIP — Zero-Shot)
- **Scene Types**: Urban, suburban, rural, forest, mountain, coastal, desert, indoor, farm, industrial
- **Weather Detection**: Clear, partly cloudy, overcast, rainy, foggy, snowy, stormy, hazy
- **Time of Day**: Daytime, sunset, sunrise, nighttime, dusk
- **Lighting Conditions**: Bright sunlight, diffused, low light, artificial, backlit

### 🏛️ Specialist Recognition
- **Religious Structures**: Mosque, Hindu temple, church, gurudwara, pagoda, shrine
- **Building Types**: Residential, commercial, industrial, historical, under construction
- **Natural Features**: Mountains, rivers/lakes, sea/beach, forest, grassland, desert, snow
- **Road Conditions**: Dry, wet, flooded, under construction

### 🌍 Environment Analysis (Pixel-Based)
- ☁️ Cloud coverage percentage
- 🎨 Sky color estimation
- 🌿 Greenery/vegetation percentage
- 🌧️ Rain likelihood prediction
- 👁️ Visibility level assessment
- 💡 Brightness analysis
- 🎨 Dominant color palette extraction
- 🏙️ Urban/crowd/traffic density metrics
- 🏗️ Construction activity detection

---

## 📸 Screenshots

<div align="center">
  <img src="docs/demo.png" alt="SceneSense Demo" width="800"/>
  <p><i>Real-time scene analysis with overlay visualization</i></p>
</div>

---

## 🏗️ Architecture

```
SceneSense/
├── 🔧 backend/              # FastAPI server with AI models
│   ├── main.py              # Application entry point
│   ├── requirements.txt     # Python dependencies
│   └── app/
│       ├── models/          # AI model wrappers
│       │   ├── yolo_model.py       # Object detection
│       │   ├── clip_model.py       # Scene classification
│       │   └── scene_classifier.py # Specialist classifiers
│       ├── analyzers/       # Analysis engines
│       │   ├── environment_analyzer.py  # Pixel-based analysis
│       │   ├── spatial_analyzer.py      # Spatial relationships
│       │   ├── llm_describer.py         # Natural language generation
│       │   └── description_generator.py # Scene descriptions
│       └── processors/      # Frame processing
│           ├── frame_pipeline.py        # Model orchestration
│           └── overlay_renderer.py      # Visualization
├── 🎨 frontend/             # React + TypeScript UI
│   └── src/
│       ├── App.tsx          # Main application shell
│       ├── hooks/
│       │   └── useSceneAnalysis.ts  # Backend integration
│       └── components/
│           ├── VideoPanel.tsx        # Live video display
│           ├── AnalysisPanel.tsx     # Analysis results
│           └── OverlayCanvas.tsx     # Canvas overlay
└── 📦 scripts/
    ├── download_models.py   # Model weight downloader
    └── test_pipeline.py     # Pipeline smoke test
```

---

## 📋 Requirements

- **Python**: 3.10 or higher
- **Node.js**: 18 or higher
- **GPU**: Recommended (NVIDIA CUDA or Apple MPS). CPU supported but slower.

---

## 🔧 Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/M-Mahek-03/SceneSense-AI.git
cd SceneSense-AI
```

### 2️⃣ Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r SceneSense/backend/requirements.txt

# Install CLIP (requires direct git install)
pip install git+https://github.com/openai/CLIP.git
```

### 3️⃣ Download AI Models

```bash
# Download YOLOv8 nano (fastest) + CLIP ViT-B/32
python SceneSense/scripts/download_models.py

# For better accuracy, use a larger YOLO model:
python SceneSense/scripts/download_models.py --model yolov8s
```

**Model Cache Locations:**
- YOLO: `~/.cache/ultralytics/`
- CLIP: `~/.cache/clip/`

### 4️⃣ Install Frontend Dependencies

```bash
cd SceneSense/frontend
npm install
```

---

## 🚀 Running the Application

### Start the Backend Server

```bash
cd SceneSense/backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Environment Variables** (optional):

| Variable            | Default             | Description                           |
|---------------------|---------------------|---------------------------------------|
| `SCENESENSE_DEVICE` | `auto`              | Device: `auto`, `cuda`, `mps`, `cpu`  |
| `YOLO_MODEL_PATH`   | `yolov8n.pt`        | YOLO model file path                  |
| `CORS_ORIGINS`      | `http://localhost:3000` | Comma-separated allowed origins   |

### Start the Frontend

```bash
cd SceneSense/frontend
npm run dev
```

🌐 Open **http://localhost:3000** in your browser

---

## 📡 API Reference

| Method | Endpoint                   | Description                                      |
|--------|----------------------------|--------------------------------------------------|
| GET    | `/api/v1/health`           | Health check endpoint                            |
| POST   | `/api/v1/analyze/frame`    | Analyze single image (JPEG/PNG)                  |
| POST   | `/api/v1/analyze/video`    | Analyze uploaded video (NDJSON stream)           |
| GET    | `/api/v1/stream/webcam`    | MJPEG stream from server webcam with overlay     |
| WS     | `/api/v1/ws/webcam`        | WebSocket — JSON analysis + rendered frame       |

📚 **Interactive API Documentation**: http://localhost:8000/docs

---

## 🧪 Testing

### Test Pipeline Without Server

```bash
# Test with synthetic frame
python SceneSense/scripts/test_pipeline.py

# Test with real image
python SceneSense/scripts/test_pipeline.py --image /path/to/image.jpg
```

---

## ⚡ Performance

| Hardware                | Approx. FPS  | Notes                              |
|-------------------------|--------------|-------------------------------------|
| NVIDIA GPU (CUDA)       | 20–30 FPS    | Best performance                    |
| Apple M-series (MPS)    | 10–18 FPS    | Good performance on Mac             |
| CPU only                | 2–5 FPS      | Functional but slower               |

> 💡 **Tip**: CLIP runs every 5 frames by default to reduce compute load. Adjust `CLIP_EVERY_N_FRAMES` in `frame_pipeline.py` to tune performance.

---

## 🔒 Privacy & Security

- ✅ No video or frames written to disk during analysis
- ✅ No data sent to external services
- ✅ WebSocket sessions are stateless
- ✅ All processing happens locally on your machine
- ✅ No API keys or cloud services required

---

## 🛠️ Technology Stack

### Backend
- **FastAPI** — Modern, fast web framework
- **YOLOv8** — State-of-the-art object detection
- **CLIP** — Zero-shot classification
- **OpenCV** — Image processing
- **PyTorch** — Deep learning framework
- **Ultralytics** — YOLO implementation

### Frontend
- **React 18** — UI library
- **TypeScript** — Type safety
- **Vite** — Build tool
- **TailwindCSS** — Styling
- **Framer Motion** — Animations
- **Lucide React** — Icons

---

## 📦 Upgrading Models

### Upgrade to YOLOv11

```bash
pip install ultralytics --upgrade

# Set environment variable
export YOLO_MODEL_PATH=yolo11n.pt

# Or download directly
python SceneSense/scripts/download_models.py --model yolo11n
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Mahek Mukadam**
- GitHub: [@M-Mahek-03](https://github.com/M-Mahek-03)
- Email: mnmukadam04@gmail.com

---

## 🙏 Acknowledgments

- [YOLOv8](https://github.com/ultralytics/ultralytics) by Ultralytics
- [CLIP](https://github.com/openai/CLIP) by OpenAI
- [FastAPI](https://fastapi.tiangolo.com/) by Sebastián Ramírez
- [React](https://reactjs.org/) by Meta

---

## 📞 Support

If you encounter any issues or have questions, please:
1. Check the [Issues](https://github.com/M-Mahek-03/SceneSense-AI/issues) page
2. Open a new issue with detailed information
3. Reach out via email

---

<div align="center">
  Made with ❤️ by Mahek Mukadam
  
  ⭐ Star this repo if you find it useful!
</div>
