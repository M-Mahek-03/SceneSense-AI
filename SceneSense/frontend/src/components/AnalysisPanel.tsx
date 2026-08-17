/**
 * AnalysisPanel — mirrors SpatialLM's Rerun viewer sidebar.
 *
 * SpatialLM outputs: Wall, Door, Window, Bbox entities.
 * Rerun renders them in a hierarchical entity tree:
 *   world/
 *     arch/   ← walls, doors, windows
 *     bbox/   ← furniture objects
 *     dyn/    ← people, vehicles
 *
 * Each entity row has: colored class swatch + label + spatial metadata.
 * Bottom panel shows environment properties (like Rerun's Selection panel).
 */
import React from "react";
import { motion, AnimatePresence } from "framer-motion";
import type { SceneAnalysis, FurnitureItem } from "../types";

interface Props { analysis: SceneAnalysis | null; }

const CLASS_COLOR: Record<string, string> = {
  wall:"#94a3b8", ceiling:"#cbd5e1", floor:"#a3a3a3",
  door:"#60a5fa", window:"#38bdf8", curtain:"#c4b5fd",
  sofa:"#f97316", couch:"#f97316", chair:"#fb923c",
  bed:"#e879f9", "dining table":"#a78bfa", table:"#a78bfa",
  desk:"#818cf8", cabinet:"#6ee7b7", wardrobe:"#34d399",
  shelf:"#4ade80", bookcase:"#86efac", bench:"#fcd34d",
  stool:"#fbbf24", tv:"#f43f5e", laptop:"#f43f5e",
  "potted plant":"#4ade80", person:"#38bdf8", car:"#60a5fa",
  refrigerator:"#34d399", sink:"#67e8f9", _other:"#94a3b8",
};
const cc = (l: string) => CLASS_COLOR[l.toLowerCase()] ?? CLASS_COLOR._other;

const ARCH = new Set(["wall","door","window","ceiling","floor"]);
const DYN  = new Set(["person","car","truck","bus","bicycle","motorcycle","dog","cat","bird"]);

function cleanLabel(s?: string): string {
  if (!s) return "";
  for (const p of ["a photo of a ","a photo of an ","a photo of ","a photo taken ","a photo ","taken ","showing "])
    if (s.toLowerCase().startsWith(p)) { s = s.slice(p.length); break; }
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export default function AnalysisPanel({ analysis }: Props) {
  return (
    <div style={S.panel}>
      {/* Header */}
      <div style={S.header}>
        <div style={{ display:"flex", alignItems:"center", gap:8 }}>
          <BboxIcon />
          <div>
            <div style={S.htitle}>Scene Layout</div>
            <div style={S.hsub}>
              {analysis?.spatial?.room_type && analysis.spatial.room_type !== "unknown"
                ? <><span style={{ color:"#a78bfa" }}>{analysis.spatial.room_type}</span> · SpatialLM entities</>
                : "SpatialLM entity output"
              }
            </div>
          </div>
        </div>
        {analysis?.processing_ms != null && (
          <span style={{ fontSize:10, color:"var(--t3)", fontFamily:"var(--mono)" }}>
            {analysis.processing_ms}ms
          </span>
        )}
      </div>

      {!analysis
        ? <IdleState />
        : <div style={S.body}>
            <ModelObservation text={analysis.description} />
            <EntityTree analysis={analysis} />
            <SelectionPanel analysis={analysis} />
          </div>
      }
    </div>
  );
}

/* ── Model Observation ── */
function ModelObservation({ text }: { text: string }) {
  return (
    <div style={S.obsCard}>
      <div style={{ display:"flex", alignItems:"center", gap:6, marginBottom:7 }}>
        <div style={S.obsDot} />
        <span style={S.obsLabel}>LLM · scene description</span>
      </div>
      <AnimatePresence mode="wait">
        <motion.p key={text.slice(0,30)} style={S.obsText}
          initial={{opacity:0,y:3}} animate={{opacity:1,y:0}} exit={{opacity:0}}
          transition={{duration:0.2}}>
          {text}
        </motion.p>
      </AnimatePresence>
    </div>
  );
}

/* ── Entity Tree ── */
function EntityTree({ analysis }: { analysis: SceneAnalysis }) {
  const { yolo, spatial } = analysis;
  const indoor = analysis.environment.scene_context === "indoor";
  const furn = indoor ? (spatial?.furniture ?? []) : [];

  // Build label → count map
  const counts: Record<string,number> = {};
  for (const d of yolo.detections)
    counts[d.label] = (counts[d.label] ?? 0) + 1;

  const all = Object.entries(counts).sort(([,a],[,b]) => b - a);
  const arch = all.filter(([l]) => ARCH.has(l));
  const dyn  = all.filter(([l]) => DYN.has(l));
  const bbox = all.filter(([l]) => !ARCH.has(l) && !DYN.has(l));

  if (all.length === 0) return null;

  return (
    <div style={S.tree}>
      {/* world/ header */}
      <div style={S.treeRoot}>
        <span style={S.treeMono}>world /</span>
        <span style={{ ...S.treeMono, color:"var(--t3)" }}>{yolo.total} entities</span>
      </div>

      {arch.length > 0 && (
        <TreeGroup path="arch" title="Architecture" entries={arch} furn={[]} />
      )}
      {bbox.length > 0 && (
        <TreeGroup path="bbox" title="Objects · Bbox" entries={bbox} furn={furn} />
      )}
      {dyn.length > 0 && (
        <TreeGroup path="dyn" title="Dynamic" entries={dyn} furn={[]} />
      )}
    </div>
  );
}

function TreeGroup({ path, title, entries, furn }: {
  path: string;
  title: string;
  entries: [string,number][];
  furn: FurnitureItem[];
}) {
  return (
    <div style={{ borderBottom:"1px solid var(--border)" }}>
      {/* group header — path style like Rerun */}
      <div style={S.groupRow}>
        <span style={{ fontSize:9, color:"var(--t3)", marginRight:2 }}>▾</span>
        <span style={S.treeMono}>{path}/</span>
        <span style={{ ...S.treeMono, color:"var(--t3)", fontWeight:400 }}>{title}</span>
      </div>

      {entries.map(([label, count], i) => {
        const color = cc(label);
        const fi = furn.find(f =>
          f.label.toLowerCase().includes(label.toLowerCase()) ||
          label.toLowerCase().includes(f.label.toLowerCase())
        );
        return (
          <motion.div key={label} style={S.entityRow}
            initial={{ opacity:0, x:-4 }} animate={{ opacity:1, x:0 }}
            transition={{ delay: i * 0.035, duration:0.15 }}>
            {/* class color swatch — matches overlay */}
            <div style={{ width:10, height:10, borderRadius:2,
              background:color, flexShrink:0, marginTop:1 }} />
            <div style={{ flex:1, minWidth:0 }}>
              <div style={{ display:"flex", alignItems:"center", gap:6 }}>
                <span style={S.entityLabel}>{label}</span>
                {fi?.position && (
                  <span style={S.entityMeta}>{fi.position}</span>
                )}
                {count > 1 && (
                  <span style={{ ...S.entityMeta, color:"var(--t3)" }}>×{count}</span>
                )}
              </div>
              {fi && (fi.size || fi.zone) && (
                <div style={{ display:"flex", gap:4, marginTop:2 }}>
                  {fi.size && (
                    <span style={{ fontSize:9, padding:"0px 5px", borderRadius:3,
                      color, background:color+"18", border:`1px solid ${color}33` }}>
                      {fi.size}
                    </span>
                  )}
                  {fi.zone && (
                    <span style={{ fontSize:9, color:"var(--t3)" }}>{fi.zone}</span>
                  )}
                </div>
              )}
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}

/* ── Selection Panel (Rerun's property inspector) ── */
function SelectionPanel({ analysis }: { analysis: SceneAnalysis }) {
  const { environment:e, spatial, clip } = analysis;
  const indoor = e.scene_context === "indoor";

  const props: { k:string; v:string; c?:string }[] = [];
  if (clip?.scene_type)   props.push({ k:"scene_type",  v:cleanLabel(clip.scene_type.label) });
  if (clip?.lighting)     props.push({ k:"lighting",    v:cleanLabel(clip.lighting.label),   c:"#fbbf24" });
  if (clip?.time_of_day)  props.push({ k:"time_of_day", v:cleanLabel(clip.time_of_day.label),c:"#fb923c" });
  if (!indoor && clip?.weather) props.push({ k:"weather", v:cleanLabel(clip.weather.label),  c:"#60a5fa" });
  props.push({ k:"brightness", v:`${e.brightness.toFixed(0)} / 255`, c:"#a78bfa" });
  if (indoor && spatial?.estimated_width_m > 0)
    props.push({ k:"room_size",
      v:`${spatial.estimated_width_m.toFixed(1)}×${spatial.estimated_depth_m.toFixed(1)}×${spatial.estimated_height_m.toFixed(1)}m`,
      c:"#6ee7b7" });
  if (e.visibility && e.visibility !== "good" && e.visibility !== "excellent")
    props.push({ k:"visibility", v:e.visibility, c:"#f97316" });

  const surfaces = indoor && spatial ? [
    { l:"floor",   v:spatial.floor_pct,   c:"#f97316" },
    { l:"wall",    v:spatial.wall_pct,    c:"#60a5fa" },
    { l:"ceiling", v:spatial.ceiling_pct, c:"#94a3b8" },
  ].filter(r => r.v > 0) : [];

  if (props.length === 0 && surfaces.length === 0) return null;

  return (
    <div style={S.selection}>
      {/* header like Rerun "Selection" panel */}
      <div style={S.selectionHead}>
        <span style={S.treeMono}>world / environment</span>
      </div>

      {/* Key-value properties */}
      {props.map((p, i) => (
        <div key={i} style={S.propRow}>
          <span style={S.propKey}>{p.k}</span>
          <span style={{ ...S.propVal, color: p.c ?? "var(--t1)" }}>{p.v}</span>
        </div>
      ))}

      {/* Surface coverage bars */}
      {surfaces.length > 0 && (
        <div style={{ padding:"6px 10px 8px" }}>
          {surfaces.map(r => (
            <div key={r.l} style={{ display:"flex", alignItems:"center", gap:7, marginBottom:5 }}>
              <span style={{ fontSize:10, color:"var(--t3)", width:42, fontFamily:"var(--mono)" }}>
                {r.l}
              </span>
              <div style={{ flex:1, height:2, background:"rgba(255,255,255,0.06)",
                borderRadius:1, overflow:"hidden", position:"relative" as const }}>
                <motion.div
                  style={{ position:"absolute", left:0, top:0, height:"100%",
                    background:r.c, borderRadius:1 }}
                  initial={{ width:0 }}
                  animate={{ width:`${Math.min(100, r.v)}%` }}
                  transition={{ duration:0.8, ease:"easeOut" }}
                />
              </div>
              <span style={{ fontSize:9, fontFamily:"var(--mono)", color:r.c, width:28, textAlign:"right" }}>
                {r.v.toFixed(0)}%
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ── Idle ── */
function IdleState() {
  return (
    <div style={{ flex:1, display:"flex", flexDirection:"column",
      alignItems:"center", justifyContent:"center", gap:20, padding:48 }}>
      <BboxIcon size={40} dim />
      <div style={{ textAlign:"center" }}>
        <div style={{ fontSize:13, color:"var(--t2)", fontWeight:500, marginBottom:5 }}>
          No scene loaded
        </div>
        <div style={{ fontSize:11, color:"var(--t3)", lineHeight:1.65, maxWidth:210 }}>
          Start the camera or upload an image to run SpatialLM-style spatial analysis
        </div>
      </div>
    </div>
  );
}

/* ── Icons ── */
function BboxIcon({ size=16, dim=false }: { size?:number; dim?:boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" opacity={dim?0.18:1}>
      <path d="M8 1.5L14 5v6l-6 3.5L2 11V5l6-3.5z" stroke="#a78bfa" strokeWidth="0.9"/>
      <path d="M2 5l6 3.5L14 5" stroke="#a78bfa" strokeWidth="0.9"/>
      <path d="M8 8.5V15" stroke="rgba(167,139,250,0.5)" strokeWidth="0.9"/>
      <circle cx="8" cy="8.5" r="1" fill="#f97316"/>
    </svg>
  );
}

/* ── Styles ── */
const S: Record<string, React.CSSProperties> = {
  panel: {
    display:"flex", flexDirection:"column", height:"100%",
    background:"var(--bg-panel)", border:"1px solid var(--border)",
    borderRadius:8, overflow:"hidden", fontFamily:"var(--sans)",
  },
  header: {
    display:"flex", alignItems:"center", justifyContent:"space-between",
    padding:"10px 12px", borderBottom:"1px solid var(--border)",
    background:"var(--bg-card)", flexShrink:0,
  },
  htitle: { fontSize:13, fontWeight:600, color:"var(--t1)", marginBottom:2 },
  hsub: { fontSize:9, color:"var(--t3)", letterSpacing:"0.02em" },
  body: {
    flex:1, overflowY:"auto", padding:"8px 10px",
    display:"flex", flexDirection:"column", gap:10,
  },
  // Observation card
  obsCard: {
    background:"rgba(167,139,250,0.06)",
    border:"1px solid rgba(167,139,250,0.18)",
    borderRadius:6, padding:"9px 11px",
  },
  obsDot: {
    width:5, height:5, borderRadius:"50%",
    background:"#a78bfa", boxShadow:"0 0 4px #a78bfa",
    animation:"pulse-dot 2s ease-in-out infinite", flexShrink:0,
  },
  obsLabel: { fontSize:9, fontWeight:600, letterSpacing:"0.12em",
    color:"rgba(167,139,250,0.55)", textTransform:"uppercase", fontFamily:"var(--mono)" },
  obsText: { fontSize:12, lineHeight:1.7, color:"var(--t1)", margin:0, fontStyle:"italic" },
  // Entity tree
  tree: {
    border:"1px solid var(--border)", borderRadius:6, overflow:"hidden",
  },
  treeRoot: {
    display:"flex", alignItems:"center", justifyContent:"space-between",
    padding:"5px 10px",
    background:"rgba(255,255,255,0.025)",
    borderBottom:"1px solid var(--border)",
  },
  treeMono: { fontSize:10, fontFamily:"var(--mono)", color:"var(--t2)",
    fontWeight:500, letterSpacing:"0.03em" },
  groupRow: {
    display:"flex", alignItems:"center", gap:5,
    padding:"4px 10px",
    background:"rgba(255,255,255,0.015)",
    borderBottom:"1px solid rgba(255,255,255,0.04)",
  },
  entityRow: {
    display:"flex", alignItems:"flex-start", gap:8,
    padding:"5px 10px 5px 18px",
    borderBottom:"1px solid rgba(255,255,255,0.025)",
    cursor:"default",
  },
  entityLabel: { fontSize:12, color:"var(--t1)", fontWeight:500 },
  entityMeta: { fontSize:10, color:"var(--t2)" },
  // Selection panel
  selection: {
    border:"1px solid var(--border)", borderRadius:6, overflow:"hidden",
  },
  selectionHead: {
    padding:"5px 10px",
    background:"rgba(255,255,255,0.025)",
    borderBottom:"1px solid var(--border)",
  },
  propRow: {
    display:"flex", justifyContent:"space-between", alignItems:"center",
    padding:"4px 10px",
    borderBottom:"1px solid rgba(255,255,255,0.025)",
  },
  propKey: { fontSize:10, color:"var(--t3)", fontFamily:"var(--mono)" },
  propVal: { fontSize:11, fontWeight:500, fontFamily:"var(--mono)",
    textAlign:"right", maxWidth:"58%",
    overflow:"hidden", textOverflow:"ellipsis", whiteSpace:"nowrap" },
};
