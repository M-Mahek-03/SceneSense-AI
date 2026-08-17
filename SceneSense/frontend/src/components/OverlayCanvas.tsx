/**
 * OverlayCanvas — mirrors SpatialLM's Rerun visualization exactly:
 *
 * SpatialLM outputs structured entities (Wall, Bbox, Door, Window) and
 * Rerun renders them as colored 3D boxes on a white background.
 * We replicate that on 2D:
 *
 *  - Segmentation contour (or bbox-derived shape) = the "Bbox" outline
 *  - Per entity-class color matching SpatialLM's Rerun palette
 *  - Thin 1.5px stroke, faint fill — exactly Rerun's Boxes3D rendering
 *  - Simulated 3D depth: a back-face offset + connecting edges
 *  - White pill label with colored left bar — Rerun's entity label style
 *  - Thin dashed leader line connecting label to object
 *  - Smooth lerp position tracking, fade in/out
 *
 * IMPORTANT: detections arrive already scaled to display pixels from VideoPanel.
 * This component does NO additional scaling.
 */
import { useEffect, useRef } from "react";
import type { Detection } from "../types";

interface Props {
  detections: Detection[];
  width: number;
  height: number;
}

// SpatialLM / Rerun entity color palette
// wall=slate, door/window=blue, furniture=orange family, people=cyan
const CLASS_COLOR: Record<string, string> = {
  wall: "#94a3b8", ceiling: "#cbd5e1", floor: "#a3a3a3",
  door: "#60a5fa", window: "#38bdf8",
  curtain: "#c4b5fd", carpet: "#a5b4fc",
  sofa: "#f97316", couch: "#f97316", chair: "#fb923c",
  bed: "#e879f9", pillow: "#f0abfc",
  "dining table": "#a78bfa", table: "#a78bfa", desk: "#818cf8",
  cabinet: "#6ee7b7", wardrobe: "#34d399", shelf: "#4ade80",
  bookcase: "#86efac", bench: "#fcd34d", stool: "#fbbf24",
  tv: "#f43f5e", monitor: "#fb7185", laptop: "#f43f5e",
  "potted plant": "#4ade80", vase: "#86efac", painting: "#f9a8d4",
  person: "#38bdf8", dog: "#6ee7b7", cat: "#a5f3fc",
  car: "#60a5fa", bicycle: "#93c5fd", motorcycle: "#7dd3fc",
  refrigerator: "#34d399", microwave: "#6ee7b7", sink: "#67e8f9",
  toilet: "#bae6fd", "cell phone": "#f43f5e",
  _other: "#94a3b8",
};
const getColor = (label: string) =>
  CLASS_COLOR[label.toLowerCase()] ?? CLASS_COLOR._other;

interface TrackedBox {
  id: string;
  label: string;
  category: string;
  // lerped display coords (already in display pixels)
  x1: number; y1: number; x2: number; y2: number;
  tx1: number; ty1: number; tx2: number; ty2: number;
  // polygon points (display pixels, flat [x0,y0,x1,y1,...])
  pts: number[];
  tpts: number[];
  hasMask: boolean;
  alpha: number;
  ttl: number;
}

const LERP   = 0.18;
const FADE_I = 0.12;
const FADE_O = 0.07;
const TTL    = 12;

export default function OverlayCanvas({ detections, width, height }: Props) {
  const canvasRef  = useRef<HTMLCanvasElement>(null);
  const trackedRef = useRef<Map<string, TrackedBox>>(new Map());
  const rafRef     = useRef<number>(0);

  // Sync buffer size — also clear tracked state on resize (prevents stale boxes at wrong scale)
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    if (c.width  !== width)  { c.width  = width;  trackedRef.current.clear(); }
    if (c.height !== height) { c.height = height; trackedRef.current.clear(); }
  }, [width, height]);

  // Merge detections — coords are already in display pixels
  useEffect(() => {
    const map = trackedRef.current;

    // If no detections at all, age everything out fast so stale boxes disappear
    if (detections.length === 0) {
      map.forEach(b => { b.ttl = 0; });
      return;
    }

    map.forEach(b => { b.ttl = Math.max(b.ttl - 1, 0); });

    for (const d of detections) {
      const [x1, y1, x2, y2] = d.bbox;
      const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
      const hasMask = !!(d.contour && d.contour.length >= 6);
      // pts are already display-scaled (VideoPanel applied sx/sy to contour too)
      const pts = hasMask ? d.contour! : buildEllipsePts(x1, y1, x2, y2, 28);

      let bestKey = "", bestDist = 180;
      map.forEach((b, k) => {
        if (b.label !== d.label) return;
        const dist = Math.hypot((b.tx1+b.tx2)/2 - cx, (b.ty1+b.ty2)/2 - cy);
        if (dist < bestDist) { bestDist = dist; bestKey = k; }
      });

      if (bestKey) {
        const b = map.get(bestKey)!;
        b.tx1 = x1; b.ty1 = y1; b.tx2 = x2; b.ty2 = y2;
        b.hasMask = hasMask; b.ttl = TTL;
        if (b.pts.length !== pts.length) b.pts = [...pts];
        b.tpts = pts;
      } else {
        const id = `${d.label}-${Math.random().toString(36).slice(2,6)}`;
        map.set(id, {
          id, label: d.label, category: d.category,
          x1, y1, x2, y2, tx1:x1, ty1:y1, tx2:x2, ty2:y2,
          pts: [...pts], tpts: pts, hasMask,
          alpha: 0, ttl: TTL,
        });
      }
    }
    map.forEach((b, k) => { if (b.ttl === 0 && b.alpha < 0.01) map.delete(k); });
  }, [detections]);

  // rAF draw loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const draw = () => {
      const ctx = canvas.getContext("2d");
      if (!ctx) { rafRef.current = requestAnimationFrame(draw); return; }
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const dead: string[] = [];
      trackedRef.current.forEach((b, key) => {
        b.x1 = lerp(b.x1, b.tx1, LERP); b.y1 = lerp(b.y1, b.ty1, LERP);
        b.x2 = lerp(b.x2, b.tx2, LERP); b.y2 = lerp(b.y2, b.ty2, LERP);
        for (let i = 0; i < b.pts.length && i < b.tpts.length; i++)
          b.pts[i] = lerp(b.pts[i], b.tpts[i], LERP);
        const ta = b.ttl > 0 ? 1 : 0;
        b.alpha = lerp(b.alpha, ta, b.ttl > 0 ? FADE_I : FADE_O);
        if (b.alpha < 0.008 && b.ttl === 0) { dead.push(key); return; }
        drawEntity(ctx, b, canvas.width, canvas.height);
      });
      dead.forEach(k => trackedRef.current.delete(k));
      rafRef.current = requestAnimationFrame(draw);
    };
    rafRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafRef.current);
  }, []);

  return (
    <canvas ref={canvasRef} width={width} height={height}
      style={{ position:"absolute", inset:0, width:"100%", height:"100%", pointerEvents:"none" }}
    />
  );
}

function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }

function buildEllipsePts(x1: number, y1: number, x2: number, y2: number, n = 28): number[] {
  const cx = (x1+x2)/2, cy = (y1+y2)/2;
  const rx = (x2-x1)/2 * 0.96, ry = (y2-y1)/2 * 0.96;
  const pts: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    pts.push(cx + Math.cos(a) * rx, cy + Math.sin(a) * ry);
  }
  return pts;
}

function centroid(pts: number[]): [number, number] {
  let sx = 0, sy = 0, n = 0;
  for (let i = 0; i < pts.length; i += 2) { sx += pts[i]; sy += pts[i+1]; n++; }
  return n ? [sx/n, sy/n] : [0, 0];
}

function bboxOfPts(pts: number[]): [number,number,number,number] {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < pts.length; i += 2) {
    if (pts[i]   < minX) minX = pts[i];
    if (pts[i+1] < minY) minY = pts[i+1];
    if (pts[i]   > maxX) maxX = pts[i];
    if (pts[i+1] > maxY) maxY = pts[i+1];
  }
  return [minX, minY, maxX, maxY];
}

function drawEntity(ctx: CanvasRenderingContext2D, b: TrackedBox, _cw: number, _ch: number) {
  const { pts, alpha, label } = b;
  if (pts.length < 6) return;
  const color = getColor(label);
  const a = alpha;

  ctx.save();

  // Build polygon path
  const path = new Path2D();
  path.moveTo(pts[0], pts[1]);
  for (let i = 2; i < pts.length; i += 2) path.lineTo(pts[i], pts[i+1]);
  path.closePath();

  // 1. Faint volume fill (Rerun semi-transparent box face)
  ctx.globalAlpha = a * 0.07;
  ctx.fillStyle = color;
  ctx.fill(path);

  // 2. Back face (3D depth offset — Rerun shows 3D box perspective)
  const [bx1, by1, bx2, by2] = bboxOfPts(pts);
  const w = bx2 - bx1, h = by2 - by1;
  const depth = Math.min(w, h) * 0.09 + 3;

  ctx.globalAlpha = a * 0.2;
  ctx.strokeStyle = color;
  ctx.lineWidth = 0.8;
  ctx.lineJoin = "round";
  const back = new Path2D();
  back.moveTo(pts[0] + depth, pts[1] - depth);
  for (let i = 2; i < pts.length; i += 2)
    back.lineTo(pts[i] + depth, pts[i+1] - depth);
  back.closePath();
  ctx.stroke(back);

  // Depth connecting edges at 4 extreme corners
  ctx.lineWidth = 0.6;
  const corners: [number,number][] = [
    [bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2],
  ];
  for (const [ex, ey] of corners) {
    ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex + depth, ey - depth); ctx.stroke();
  }

  // 3. Front face — crisp colored outline (Rerun Boxes3D style)
  ctx.globalAlpha = a * 0.92;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.stroke(path);

  // 4. Label — white pill + colored left bar (Rerun entity label)
  const [cx, cy] = centroid(pts);
  const topY = by1;
  drawLabel(ctx, label, cx, topY - 6, color, a);

  ctx.restore();
}

function drawLabel(
  ctx: CanvasRenderingContext2D,
  label: string,
  cx: number, topY: number,
  color: string, alpha: number,
) {
  const text = label.charAt(0).toUpperCase() + label.slice(1);
  const font = `500 12px -apple-system,"SF Pro Text","Helvetica Neue",sans-serif`;
  ctx.font = font;
  const tw = ctx.measureText(text).width;
  const px = 8, ph = 22, r = 3;
  const pw = tw + px * 2 + 4; // +4 for accent bar
  const rx = cx - pw / 2;
  const ry = topY - ph - 2;

  // Leader line
  ctx.globalAlpha = alpha * 0.45;
  ctx.strokeStyle = color;
  ctx.lineWidth = 0.75;
  ctx.setLineDash([2, 3]);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(cx, topY);
  ctx.lineTo(cx, ry + ph);
  ctx.stroke();
  ctx.setLineDash([]);

  // White pill
  ctx.globalAlpha = alpha * 0.97;
  ctx.fillStyle = "rgba(255,255,255,0.97)";
  ctx.shadowColor = "rgba(0,0,0,0.25)";
  ctx.shadowBlur = 8;
  rrect(ctx, rx, ry, pw, ph, r);
  ctx.fill();
  ctx.shadowBlur = 0;

  // Colored left accent bar (Rerun class-color indicator)
  ctx.fillStyle = color;
  ctx.globalAlpha = alpha;
  rrect(ctx, rx, ry, 4, ph, r);
  ctx.fill();

  // Text
  ctx.globalAlpha = alpha;
  ctx.fillStyle = "#111827";
  ctx.font = font;
  ctx.textBaseline = "middle";
  ctx.fillText(text, rx + 4 + px - 2, ry + ph / 2);
  ctx.textBaseline = "alphabetic";
}

function rrect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  const rc = Math.min(r, w/2, h/2);
  ctx.beginPath();
  ctx.moveTo(x+rc, y);
  ctx.lineTo(x+w-rc, y); ctx.arcTo(x+w, y, x+w, y+rc, rc);
  ctx.lineTo(x+w, y+h-rc); ctx.arcTo(x+w, y+h, x+w-rc, y+h, rc);
  ctx.lineTo(x+rc, y+h); ctx.arcTo(x, y+h, x, y+h-rc, rc);
  ctx.lineTo(x, y+rc); ctx.arcTo(x, y, x+rc, y, rc);
  ctx.closePath();
}
