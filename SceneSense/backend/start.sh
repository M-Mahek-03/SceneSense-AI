#!/bin/bash
# SceneSense backend — run with HTTPS so Vite proxy can connect
# Usage: ./start.sh
cd "$(dirname "$0")"
uvicorn main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --ssl-certfile cert.pem \
  --ssl-keyfile key.pem \
  --reload
