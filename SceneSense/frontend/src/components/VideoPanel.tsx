import React, { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import type { InputMode, FacingMode } from "../hooks/useSceneAnalysis";
import type { Detection } from "../types";
import OverlayCanvas from "./OverlayCanvas";

interface Props {
  detections: Detection[];
  mediaStream: MediaStream | null;
  renderedFrameB64?: string;
  frameW?: number;
  frameH?: number;
  mode: InputMode;
  fps: number;
  isLoading: boolean;
  facingMode: FacingMode;
  onWebcamStart: () => void;
  onFlipCamera: () => void;
  onVideoUpload: (file: File) => void;
  onImageUpload: (file: File) => void;
  onStop: () => void;
}

export default function VideoPanel({
  detections, mediaStream, renderedFrameB64, mode,
  fps, isLoading, facingMode, onWebcamStart, onFlipCamera,
  onVideoUpload, onImageUpload, onStop,
  frameW = 640, frameH = 480,
}: Props) {
  const videoRef      = useRef<HTMLVideoElement>(null);
  const containerRef  = useRef<HTMLDivElement>(null);
  const videoInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);

  const [displaySize, setDisplaySize] = useState({ w: 640, h: 480 });
  const [imageSrc, setImageSrc]       = useState<string | null>(null);
  const [videoReady, setVideoReady]   = useState(false);  // true once camera has first frame

  // Attach stream to video element
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    if (mediaStream) {
      el.srcObject = mediaStream;
      setVideoReady(false);   // reset — wait for first frame
      el.play().catch(() => {});
    } else {
      el.srcObject = null;
      setVideoReady(false);
    }
  }, [mediaStream]);

  // Mark video ready once it has actual pixel data
  const handleVideoCanPlay = () => setVideoReady(true);

  // Track container size for overlay scaling
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() =>
      setDisplaySize({ w: el.clientWidth, h: el.clientHeight })
    );
    ro.observe(el);
    setDisplaySize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);

  // Decode rendered frame for image/video modes
  useEffect(() => {
    if (!renderedFrameB64) return;
    const img = new Image();
    img.onload = () => setImageSrc(`data:image/jpeg;base64,${renderedFrameB64}`);
    img.src = `data:image/jpeg;base64,${renderedFrameB64}`;
  }, [renderedFrameB64]);

  useEffect(() => { setImageSrc(null); setVideoReady(false); }, [mode]);

  // Scale bbox + contour from backend 640×480 → display pixels
  const sx = displaySize.w / frameW;
  const sy = displaySize.h / frameH;
  const scaledDets: Detection[] = detections.map(d => ({
    ...d,
    bbox: [d.bbox[0]*sx, d.bbox[1]*sy, d.bbox[2]*sx, d.bbox[3]*sy] as [number,number,number,number],
    contour: d.contour ? d.contour.map((v, i) => v * (i % 2 === 0 ? sx : sy)) : undefined,
  }));

  // Show the video element as soon as stream exists (even before first frame renders)
  // so the browser can start painting — avoids the black screen delay
  const isWebcam = mode === "webcam" && !!mediaStream;
  const hasFrame = (isWebcam && videoReady) || !!imageSrc;
  // Only show overlay once camera is actually showing frames — prevents stale detections
  const showOverlay = hasFrame && (isWebcam ? videoReady : true);

  return (
    <div style={{
      display:"flex", flexDirection:"column", height:"100%",
      borderRadius:8, overflow:"hidden",
      border:"1px solid var(--border)",
      background:"#0a0c10",
    }}>
      {/* ── Viewport ── */}
      <div ref={containerRef} style={{
        position:"relative", flex:1, background:"#080a0d",
        overflow:"hidden", display:"flex",
        alignItems:"center", justifyContent:"center", minHeight:0,
      }}>
        {/* Live camera feed — mount as soon as stream exists so browser starts painting */}
        {isWebcam && (
          <video ref={videoRef} autoPlay playsInline muted
            onCanPlay={handleVideoCanPlay}
            style={{ position:"absolute", inset:0, width:"100%", height:"100%", objectFit:"cover" }} />
        )}

        {/* Static frame (image / video upload) */}
        <AnimatePresence mode="wait">
          {!isWebcam && imageSrc && (
            <motion.img key={imageSrc.slice(-16)} src={imageSrc} alt="frame"
              initial={{ opacity:0 }} animate={{ opacity:1 }} transition={{ duration:0.12 }}
              style={{ position:"absolute", inset:0, width:"100%", height:"100%", objectFit:"contain" }}
            />
          )}
        </AnimatePresence>

        {/* AR overlay — only shown once camera has actual frames, prevents stale detections */}
        {showOverlay && (
          <OverlayCanvas detections={scaledDets} width={displaySize.w} height={displaySize.h} />
        )}

        {/* Live badge — only after camera is showing */}
        {hasFrame && (
          <div style={{
            position:"absolute", top:10, left:10,
            display:"flex", alignItems:"center", gap:5,
            padding:"3px 9px", borderRadius:20,
            background:"rgba(8,10,13,0.7)", backdropFilter:"blur(8px)",
            border:`1px solid ${isWebcam ? "rgba(127,184,160,0.3)" : "rgba(201,148,90,0.3)"}`,
          }}>
            <div style={{
              width:5, height:5, borderRadius:"50%",
              background: isWebcam ? "var(--sage)" : "var(--amber)",
              boxShadow: `0 0 5px ${isWebcam ? "var(--sage)" : "var(--amber)"}`,
              animation: isWebcam ? "pulse-dot 1.8s ease-in-out infinite" : "none",
            }}/>
            <span style={{ fontFamily:"var(--mono)", fontSize:9, letterSpacing:"0.08em",
              color: isWebcam ? "var(--sage)" : "var(--amber)" }}>
              {isWebcam ? "LIVE" : "FRAME"}
            </span>
          </div>
        )}

        {/* Object count badge */}
        {hasFrame && detections.length > 0 && (
          <div style={{
            position:"absolute", bottom:10, left:10,
            padding:"3px 9px", borderRadius:5,
            background:"rgba(8,10,13,0.7)", backdropFilter:"blur(8px)",
            border:"1px solid rgba(255,255,255,0.08)",
          }}>
            <span style={{ fontFamily:"var(--mono)", fontSize:9, color:"var(--t2)" }}>
              {detections.length} object{detections.length !== 1 ? "s" : ""}
            </span>
          </div>
        )}

        {/* FPS badge */}
        {isWebcam && fps > 0 && (
          <div style={{
            position:"absolute", bottom:10, right:10,
            padding:"3px 9px", borderRadius:5,
            background:"rgba(8,10,13,0.7)", backdropFilter:"blur(8px)",
            border:"1px solid rgba(127,184,160,0.2)",
          }}>
            <span style={{ fontFamily:"var(--mono)", fontSize:9, color:"var(--sage)" }}>{fps} fps</span>
          </div>
        )}

        {/* Scan line animation while live */}
        {isWebcam && (
          <div style={{
            position:"absolute", left:0, right:0, height:1, pointerEvents:"none",
            background:"linear-gradient(90deg,transparent,rgba(127,184,160,0.3),transparent)",
            animation:"scanline 6s linear infinite",
          }}/>
        )}

        {/* Idle / loading state */}
        {!hasFrame && (
          <div style={{
            display:"flex", flexDirection:"column", alignItems:"center",
            justifyContent:"center", width:"100%", minHeight:260, gap:14,
          }}>
            <AnimatePresence mode="wait">
              {isLoading ? (
                <motion.div key="loading"
                  initial={{opacity:0}} animate={{opacity:1}} exit={{opacity:0}}
                  style={{ display:"flex", flexDirection:"column", alignItems:"center", gap:12 }}>
                  <div style={{
                    width:32, height:32, borderRadius:"50%",
                    border:"1.5px solid rgba(255,255,255,0.06)",
                    borderTopColor:"var(--sage)",
                    animation:"spin 1s linear infinite",
                  }}/>
                  <span style={{ fontFamily:"var(--mono)", fontSize:10, color:"var(--t3)", letterSpacing:"0.1em" }}>
                    {mode === "webcam" ? "REQUESTING CAMERA" : "PROCESSING"}
                  </span>
                </motion.div>
              ) : (
                <motion.div key="idle"
                  initial={{opacity:0}} animate={{opacity:0.4}} exit={{opacity:0}}
                  style={{ display:"flex", flexDirection:"column", alignItems:"center", gap:14 }}>
                  <IdleGridSvg />
                  <span style={{ fontFamily:"var(--mono)", fontSize:10, color:"var(--t3)", letterSpacing:"0.12em" }}>
                    AWAITING INPUT
                  </span>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        )}

        {/* Initializing overlay */}
        {isWebcam && detections.length === 0 && !isLoading && (
          <motion.div initial={{opacity:0,y:4}} animate={{opacity:1,y:0}}
            style={{
              position:"absolute", bottom:14, left:"50%", transform:"translateX(-50%)",
              display:"flex", alignItems:"center", gap:8,
              padding:"6px 14px", borderRadius:20,
              background:"rgba(8,10,13,0.8)", backdropFilter:"blur(10px)",
              border:"1px solid rgba(255,255,255,0.08)",
            }}>
            <div style={{
              width:20, height:20, borderRadius:"50%",
              border:"1.5px solid rgba(255,255,255,0.06)",
              borderTopColor:"var(--sage)",
              animation:"spin 1s linear infinite", flexShrink:0,
            }}/>
            <span style={{ fontFamily:"var(--mono)", fontSize:9, color:"var(--t3)", letterSpacing:"0.08em" }}>
              INITIALIZING SPATIAL SCAN
            </span>
          </motion.div>
        )}
      </div>

      {/* ── Controls ── */}
      <div style={{
        display:"flex", alignItems:"center", gap:5, padding:"7px 8px",
        borderTop:"1px solid var(--border)",
        background:"var(--bg-input)", flexShrink:0, flexWrap:"wrap",
      }}>
        {mode !== "webcam" ? (
          <Btn primary onClick={onWebcamStart}>
            <CamSvg /> Start Camera
          </Btn>
        ) : (
          <>
            <Btn danger onClick={onStop}>■ Stop</Btn>
            <Btn onClick={onFlipCamera}>
              <FlipSvg /> {facingMode === "user" ? "Back Cam" : "Front Cam"}
            </Btn>
          </>
        )}
        <div style={{ flex:1 }}/>
        <Btn onClick={() => videoInputRef.current?.click()}>↳ Video</Btn>
        <Btn onClick={() => imageInputRef.current?.click()}>◻ Image</Btn>
        <input ref={videoInputRef} type="file" accept="video/*" style={{ display:"none" }}
          onChange={e => { const f=e.target.files?.[0]; if(f) onVideoUpload(f); e.target.value=""; }} />
        <input ref={imageInputRef} type="file" accept="image/*" style={{ display:"none" }}
          onChange={e => { const f=e.target.files?.[0]; if(f) onImageUpload(f); e.target.value=""; }} />
      </div>
    </div>
  );
}

function Btn({ children, onClick, primary, danger }: {
  children: React.ReactNode; onClick?: () => void; primary?: boolean; danger?: boolean;
}) {
  const [hov, setHov] = useState(false);
  return (
    <button onClick={onClick}
      onMouseEnter={() => setHov(true)} onMouseLeave={() => setHov(false)}
      style={{
        display:"flex", alignItems:"center", gap:5,
        padding:"5px 12px", borderRadius:5, cursor:"pointer",
        fontFamily:"var(--sans)", fontSize:11, fontWeight:500,
        transition:"all 0.12s",
        background: primary ? (hov?"rgba(127,184,160,0.2)":"rgba(127,184,160,0.1)")
                  : danger  ? (hov?"rgba(217,112,112,0.2)":"rgba(217,112,112,0.08)")
                  :            (hov?"rgba(255,255,255,0.07)":"rgba(255,255,255,0.03)"),
        color:  primary ? "var(--sage)" : danger ? "var(--red)" : "var(--t2)",
        border: `1px solid ${primary?"rgba(127,184,160,0.3)":danger?"rgba(217,112,112,0.25)":"var(--border)"}`,
      }}>
      {children}
    </button>
  );
}

function CamSvg() {
  return (
    <svg width="11" height="11" viewBox="0 0 12 12" fill="none">
      <rect x="1" y="3" width="8" height="6" rx="1" stroke="currentColor" strokeWidth="1"/>
      <polygon points="9,5 11,4 11,8 9,7" fill="currentColor"/>
      <circle cx="5" cy="6" r="1.5" fill="currentColor" opacity="0.7"/>
    </svg>
  );
}
function FlipSvg() {
  return (
    <svg width="11" height="11" viewBox="0 0 12 12" fill="none">
      <path d="M1.5 6a4.5 4.5 0 0 1 4.5-4.5A4.5 4.5 0 0 1 9.5 3" stroke="currentColor" strokeWidth="1" strokeLinecap="round"/>
      <path d="M10.5 6a4.5 4.5 0 0 1-4.5 4.5A4.5 4.5 0 0 1 2.5 9" stroke="currentColor" strokeWidth="1" strokeLinecap="round"/>
      <polyline points="9.5,1 9.5,3 7.5,3" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round"/>
      <polyline points="2.5,11 2.5,9 4.5,9" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round"/>
    </svg>
  );
}
function IdleGridSvg() {
  return (
    <svg width="80" height="60" viewBox="0 0 80 60" fill="none">
      <rect x="5" y="5" width="70" height="50" rx="3" stroke="rgba(232,230,225,0.12)" strokeWidth="0.8"/>
      <line x1="40" y1="5" x2="40" y2="55" stroke="rgba(127,184,160,0.2)" strokeWidth="0.5" strokeDasharray="3 4"/>
      <line x1="5"  y1="30" x2="75" y2="30" stroke="rgba(127,184,160,0.2)" strokeWidth="0.5" strokeDasharray="3 4"/>
      <rect x="10" y="10" width="22" height="16" rx="1.5" stroke="rgba(201,148,90,0.35)" strokeWidth="0.7"/>
      <rect x="48" y="10" width="22" height="16" rx="1.5" stroke="rgba(201,148,90,0.35)" strokeWidth="0.7"/>
      <rect x="10" y="34" width="22" height="16" rx="1.5" stroke="rgba(107,159,212,0.35)" strokeWidth="0.7"/>
      <rect x="48" y="34" width="22" height="16" rx="1.5" stroke="rgba(107,159,212,0.35)" strokeWidth="0.7"/>
      <circle cx="40" cy="30" r="2.5" fill="rgba(201,148,90,0.5)"/>
    </svg>
  );
}
