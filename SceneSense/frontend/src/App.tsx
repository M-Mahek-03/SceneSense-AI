import React from "react";
import VideoPanel from "./components/VideoPanel";
import AnalysisPanel from "./components/AnalysisPanel";
import { useSceneAnalysis } from "./hooks/useSceneAnalysis";

export default function App() {
  const {
    analysis, mode, isLoading, error, fps, wsConnected,
    mediaStream, facingMode, startWebcam, flipCamera,
    analyzeVideo, analyzeImage, stopAll,
  } = useSceneAnalysis();

  const live = mode === "webcam";
  const room = analysis?.spatial?.room_type;

  return (
    <div style={{
      display:"flex", flexDirection:"column",
      height:"100vh", overflow:"hidden",
      background:"var(--bg)", fontFamily:"var(--sans)",
    }}>
      {/* ── Top bar ── */}
      <header style={{
        display:"flex", alignItems:"center", justifyContent:"space-between",
        padding:"0 16px", height:46, flexShrink:0,
        background:"var(--bg-panel)",
        borderBottom:"1px solid var(--border)",
      }}>
        {/* Brand */}
        <div style={{ display:"flex", alignItems:"center", gap:9 }}>
          <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
            <rect x="2" y="2" width="16" height="16" rx="2" stroke="rgba(232,230,225,0.3)" strokeWidth="0.8"/>
            <line x1="10" y1="2" x2="10" y2="18" stroke="var(--sage)" strokeWidth="0.7" strokeDasharray="2 2"/>
            <line x1="2" y1="10" x2="18" y2="10" stroke="var(--sage)" strokeWidth="0.7" strokeDasharray="2 2"/>
            <circle cx="10" cy="10" r="2" fill="var(--amber)"/>
          </svg>
          <span style={{ fontSize:13, fontWeight:600, color:"var(--t1)", letterSpacing:"-0.01em" }}>
            SceneSense
          </span>
          <span style={{
            fontSize:9, color:"var(--sage)", border:"1px solid rgba(127,184,160,0.25)",
            padding:"1px 6px", borderRadius:3, fontFamily:"var(--mono)", letterSpacing:"0.06em",
          }}>SPATIAL</span>
        </div>

        {/* Centre status */}
        <div style={{
          position:"absolute", left:"50%", transform:"translateX(-50%)",
          display:"flex", alignItems:"center", gap:8,
        }}>
          <div style={{
            display:"flex", alignItems:"center", gap:6,
            padding:"4px 12px", borderRadius:20,
            background: mode !== "idle" ? "rgba(255,255,255,0.04)" : "transparent",
            border: mode !== "idle" ? "1px solid var(--border-2)" : "1px solid transparent",
          }}>
            <div style={{
              width:6, height:6, borderRadius:"50%",
              background: live ? "var(--sage)" : mode !== "idle" ? "var(--amber)" : "var(--t3)",
              boxShadow: live ? "0 0 6px var(--sage)" : "none",
              animation: mode !== "idle" ? "pulse-dot 2s ease-in-out infinite" : "none",
            }}/>
            <span style={{ fontSize:11, color:"var(--t2)", fontWeight:500 }}>
              {live ? "Live analysis" : mode !== "idle" ? `Analyzing ${mode}` : "Ready"}
            </span>
            {room && room !== "unknown" && (
              <>
                <span style={{ color:"var(--t3)" }}>·</span>
                <span style={{ fontSize:11, color:"var(--amber)", textTransform:"capitalize" }}>{room}</span>
              </>
            )}
          </div>
        </div>

        {/* Right */}
        <div style={{ display:"flex", alignItems:"center", gap:6 }}>
          {fps > 0 && (
            <div style={chip}>
              <span style={{ fontFamily:"var(--mono)", fontSize:12, fontWeight:600, color:"var(--sage)" }}>{fps}</span>
              <span style={{ fontSize:9, color:"var(--t3)" }}>fps</span>
            </div>
          )}
          {analysis?.processing_ms != null && (
            <div style={chip}>
              <span style={{ fontFamily:"var(--mono)", fontSize:12, fontWeight:600, color:"var(--blue)" }}>{analysis.processing_ms}</span>
              <span style={{ fontSize:9, color:"var(--t3)" }}>ms</span>
            </div>
          )}
          {live && (
            <div style={{
              ...chip,
              borderColor: wsConnected ? "rgba(127,184,160,0.25)" : "rgba(217,112,112,0.25)",
              background:  wsConnected ? "rgba(127,184,160,0.06)" : "rgba(217,112,112,0.06)",
            }}>
              <div style={{
                width:5, height:5, borderRadius:"50%",
                background: wsConnected ? "var(--sage)" : "var(--red)",
                boxShadow:  wsConnected ? "0 0 5px var(--sage)" : "none",
              }}/>
              <span style={{ fontSize:9, fontFamily:"var(--mono)", color: wsConnected ? "var(--sage)" : "var(--red)" }}>
                {wsConnected ? "ws" : "…"}
              </span>
            </div>
          )}
          {error && (
            <div style={{ padding:"3px 8px", borderRadius:5, background:"rgba(217,112,112,0.1)",
              border:"1px solid rgba(217,112,112,0.25)", fontSize:10, color:"var(--red)",
              maxWidth:200, overflow:"hidden", textOverflow:"ellipsis", whiteSpace:"nowrap" }}>
              ⚠ {error}
            </div>
          )}
        </div>
      </header>

      {/* ── Main ── */}
      <main style={{
        flex:1, display:"flex", gap:6, padding:6,
        overflow:"hidden", minHeight:0,
      }}>
        <div style={{ flex:"0 0 60%", minHeight:0, display:"flex", flexDirection:"column" }}>
          <VideoPanel
            detections={analysis?.yolo?.detections ?? []}
            renderedFrameB64={analysis?.rendered_frame_b64}
            frameW={analysis?.yolo?.frame_w ?? 640}
            frameH={analysis?.yolo?.frame_h ?? 480}
            mediaStream={mediaStream}
            mode={mode} fps={fps} isLoading={isLoading}
            facingMode={facingMode}
            onWebcamStart={startWebcam}
            onFlipCamera={flipCamera}
            onVideoUpload={analyzeVideo}
            onImageUpload={analyzeImage}
            onStop={stopAll}
          />
        </div>
        <div style={{ flex:"0 0 40%", minHeight:0, display:"flex", flexDirection:"column" }}>
          <AnalysisPanel analysis={analysis} />
        </div>
      </main>

      {/* ── Footer ── */}
      <footer style={{
        height:24, flexShrink:0,
        display:"flex", alignItems:"center", justifyContent:"space-between",
        padding:"0 16px",
        background:"var(--bg-panel)", borderTop:"1px solid var(--border)",
      }}>
        <div style={{ display:"flex", gap:14, alignItems:"center" }}>
          {[
            { l:"YOLOv8-seg", a: mode !== "idle" },
            { l:"CLIP ViT-L/14", a: !!analysis },
            { l:"SpatialAnalyzer", a: !!analysis?.spatial },
          ].map(({ l, a }) => (
            <div key={l} style={{ display:"flex", alignItems:"center", gap:4 }}>
              <div style={{ width:4, height:4, borderRadius:"50%",
                background: a ? "var(--sage)" : "var(--t3)",
                boxShadow: a ? "0 0 4px var(--sage)" : "none" }}/>
              <span style={{ fontSize:9, color: a ? "var(--t2)" : "var(--t3)",
                fontFamily:"var(--mono)", letterSpacing:"0.05em" }}>{l}</span>
            </div>
          ))}
        </div>
        <span style={{ fontSize:9, color:"var(--t3)", fontFamily:"var(--mono)", letterSpacing:"0.08em" }}>
          ON-DEVICE · NO STORAGE
        </span>
      </footer>
    </div>
  );
}

const chip: React.CSSProperties = {
  display:"flex", alignItems:"baseline", gap:3,
  padding:"3px 8px", borderRadius:5,
  background:"rgba(255,255,255,0.03)",
  border:"1px solid var(--border)",
};
