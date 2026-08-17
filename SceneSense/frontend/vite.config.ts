import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import fs from "fs";
import path from "path";

const BACKEND_HTTPS = "https://10.169.83.178:8000";
const BACKEND_WSS   = "wss://10.169.83.178:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    host: "0.0.0.0",
    https: {
      cert: fs.readFileSync(path.resolve(__dirname, "cert.pem")),
      key:  fs.readFileSync(path.resolve(__dirname, "key.pem")),
    },
    proxy: {
      // WebSocket MUST be declared before the broader /api rule
      "/api/v1/ws/analyze_frame": {
        target: BACKEND_WSS,
        ws: true,
        changeOrigin: true,
        secure: false,  // accept self-signed cert on backend
      },
      "/api/v1/ws/webcam": {
        target: BACKEND_WSS,
        ws: true,
        changeOrigin: true,
        secure: false,
      },
      // HTTP → HTTPS API
      "/api": {
        target: BACKEND_HTTPS,
        changeOrigin: true,
        secure: false,
      },
    },
  },
});
