/**
 * Webcam strategy:
 *  - Expose the raw MediaStream so VideoPanel can attach it to a <video> element
 *    → live feed is always smooth, no latency
 *  - Capture frames from a hidden canvas, send JPEG binary to backend over WebSocket
 *  - Backend returns JSON with rendered_frame_b64 (bounding boxes + HUD overlay)
 *  - Overlay is displayed on top of the live video via position:absolute <img>
 */
import { useCallback, useEffect, useRef, useState } from "react";
import type { SceneAnalysis } from "../types";

const API_BASE = "/api/v1";

export type InputMode = "webcam" | "video" | "image" | "idle";
export type FacingMode = "user" | "environment";   // user=front, environment=back

export function useSceneAnalysis() {
  const [analysis, setAnalysis]       = useState<SceneAnalysis | null>(null);
  const [mode, setMode]               = useState<InputMode>("idle");
  const [isLoading, setIsLoading]     = useState(false);
  const [error, setError]             = useState<string | null>(null);
  const [fps, setFps]                 = useState(0);
  const [wsConnected, setWsConnected] = useState(false);
  const [mediaStream, setMediaStream] = useState<MediaStream | null>(null);
  const [facingMode, setFacingMode]   = useState<FacingMode>("user");

  const wsRef      = useRef<WebSocket | null>(null);
  const streamRef  = useRef<MediaStream | null>(null);
  const videoEl    = useRef<HTMLVideoElement | null>(null);
  const canvasEl   = useRef<HTMLCanvasElement | null>(null);
  const rafRef     = useRef<number | null>(null);
  const fpsRef     = useRef({ frames: 0, last: Date.now() });
  const activeRef  = useRef(false);

  // ------------------------------------------------------------------
  // Webcam — accepts optional facingMode override
  // ------------------------------------------------------------------
  const startWebcam = useCallback(async (facing?: FacingMode) => {
    const useFacing = facing ?? facingMode;

    // ── Teardown any existing session inline (avoid stale stopAll closure) ──
    activeRef.current = false;
    if (rafRef.current !== null) { cancelAnimationFrame(rafRef.current); rafRef.current = null; }
    if (wsRef.current)   { try { wsRef.current.close(); } catch { /**/ } wsRef.current = null; }
    if (streamRef.current) { streamRef.current.getTracks().forEach(t => t.stop()); streamRef.current = null; }
    if (videoEl.current)   { videoEl.current.srcObject = null; videoEl.current = null; }
    setMediaStream(null);
    setAnalysis(null);
    setFps(0);
    setWsConnected(false);
    // ───────────────────────────────────────────────────────────────────────

    setMode("webcam");
    setIsLoading(true);
    setError(null);
    activeRef.current = true;

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: { ideal: useFacing },
        },
        audio: false,
      });
    } catch (e: unknown) {
      setError(`Camera error: ${e instanceof Error ? e.message : "Permission denied. Allow camera access in browser settings."}`);
      setIsLoading(false);
      activeRef.current = false;
      setMode("idle");
      return;
    }

    // Guard: user may have clicked Stop while permission dialog was open
    if (!activeRef.current) {
      stream.getTracks().forEach(t => t.stop());
      return;
    }

    setFacingMode(useFacing);
    streamRef.current = stream;
    setMediaStream(stream);

    // Hidden video element for canvas capture
    const vid = document.createElement("video");
    vid.srcObject = stream;
    vid.playsInline = true;
    vid.muted = true;
    try { await vid.play(); } catch { /* some browsers block headless play, ignore */ }
    videoEl.current = vid;

    // Canvas for JPEG encoding
    const cvs = document.createElement("canvas");
    cvs.width  = 640;
    cvs.height = 480;
    canvasEl.current = cvs;

    // WebSocket — use relative wss:// URL so Vite proxy handles it
    const wsProto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${wsProto}://${location.host}/api/v1/ws/analyze_frame`);
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    let wsReady    = false;
    let pendingAck = false;

    ws.onopen = () => {
      wsReady = true;
      setWsConnected(true);
      setIsLoading(false);
    };

    ws.onerror = () => {
      setError("WebSocket error — is the backend running?");
      setWsConnected(false);
      setIsLoading(false);
      // Don't call stopAll here (stale closure); just kill the stream
      activeRef.current = false;
      stream.getTracks().forEach(t => t.stop());
      setMediaStream(null);
      setMode("idle");
    };

    ws.onclose = () => {
      setWsConnected(false);
      // Only reset UI if we're still in webcam mode (not a user-initiated stop)
      if (activeRef.current) {
        activeRef.current = false;
        setMode("idle");
        setIsLoading(false);
      }
    };

    ws.onmessage = (ev) => {
      pendingAck = false;
      try {
        const txt = typeof ev.data === "string"
          ? ev.data : new TextDecoder().decode(ev.data);
        const data: SceneAnalysis = JSON.parse(txt);
        if (data.error) { setError(data.error); return; }
        setAnalysis(data);
        const now = Date.now();
        fpsRef.current.frames += 1;
        const elapsed = now - fpsRef.current.last;
        if (elapsed >= 1000) {
          setFps(Math.round((fpsRef.current.frames * 1000) / elapsed));
          fpsRef.current = { frames: 0, last: now };
        }
      } catch { /* skip malformed */ }
    };

    // Frame-send loop
    const loop = () => {
      if (!activeRef.current) return;
      if (wsReady && !pendingAck && ws.readyState === WebSocket.OPEN) {
        const ctx = cvs.getContext("2d")!;
        ctx.drawImage(vid, 0, 0, cvs.width, cvs.height);
        cvs.toBlob((blob) => {
          if (blob && ws.readyState === WebSocket.OPEN) {
            blob.arrayBuffer().then((buf) => { ws.send(buf); pendingAck = true; });
          }
        }, "image/jpeg", 0.75);
      }
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
  }, [facingMode]);

  const flipCamera = useCallback(() => {
    const next: FacingMode = facingMode === "user" ? "environment" : "user";
    startWebcam(next);
  }, [facingMode, startWebcam]);

  // ------------------------------------------------------------------
  // Video file upload
  // ------------------------------------------------------------------
  const analyzeVideo = useCallback(async (file: File) => {
    // inline teardown
    activeRef.current = false;
    if (rafRef.current !== null) { cancelAnimationFrame(rafRef.current); rafRef.current = null; }
    if (wsRef.current)   { try { wsRef.current.close(); } catch { /**/ } wsRef.current = null; }
    if (streamRef.current) { streamRef.current.getTracks().forEach(t => t.stop()); streamRef.current = null; }
    if (videoEl.current)   { videoEl.current.srcObject = null; videoEl.current = null; }
    setMediaStream(null); setFps(0); setWsConnected(false); setAnalysis(null);

    setMode("video");
    setIsLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/analyze/video`, { method: "POST", body: formData });
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      if (!res.body) throw new Error("No response body.");

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          try { setAnalysis(JSON.parse(line)); } catch { /* skip */ }
        }
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Video analysis failed.");
    } finally {
      setIsLoading(false);
    }
  }, []);

  // ------------------------------------------------------------------
  // Single image
  // ------------------------------------------------------------------
  const analyzeImage = useCallback(async (file: File) => {
    // inline teardown
    activeRef.current = false;
    if (rafRef.current !== null) { cancelAnimationFrame(rafRef.current); rafRef.current = null; }
    if (wsRef.current)   { try { wsRef.current.close(); } catch { /**/ } wsRef.current = null; }
    if (streamRef.current) { streamRef.current.getTracks().forEach(t => t.stop()); streamRef.current = null; }
    if (videoEl.current)   { videoEl.current.srcObject = null; videoEl.current = null; }
    setMediaStream(null); setFps(0); setWsConnected(false); setAnalysis(null);

    setMode("image");
    setIsLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/analyze/frame`, { method: "POST", body: formData });
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      setAnalysis(await res.json());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Image analysis failed.");
    } finally {
      setIsLoading(false);
    }
  }, []);

  // ------------------------------------------------------------------
  // Stop
  // ------------------------------------------------------------------
  const stopAll = useCallback(() => {
    activeRef.current = false;

    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (wsRef.current) {
      try { wsRef.current.close(); } catch { /* ignore */ }
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoEl.current) {
      videoEl.current.srcObject = null;
      videoEl.current = null;
    }

    setMediaStream(null);
    setMode("idle");
    setIsLoading(false);
    setAnalysis(null);   // ← clear stale data when switching modes
    setFps(0);
    setError(null);
    setWsConnected(false);
  }, []);

  useEffect(() => () => stopAll(), [stopAll]);

  return { analysis, mode, isLoading, error, fps, wsConnected, mediaStream, facingMode, startWebcam, flipCamera, analyzeVideo, analyzeImage, stopAll };
}
