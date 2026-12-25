import { Maximize2 } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { EvaluateResponse } from '../types/linearAlgebra';
import {
  applyHomMatrix,
  buildAffine2DFromBasis,
  interpolatePipelineAtT,
} from '../utils/mathLocal';

interface Canvas2DProps {
  evaluation: EvaluateResponse | null;
  timelineT: number;
  showGrid: boolean;
  showBasis: boolean;
  showSubspaces: boolean;
  overlayType: 'none' | 'inverse' | 'reversed';
  darkMode: boolean;
  onCommitBasisDrag: (e1: [number, number], e2: [number, number], b: [number, number]) => void;
}

interface HoverTip {
  x: number;
  y: number;
  label: string;
  wx: number;
  wy: number;
}

export function Canvas2D({
  evaluation,
  timelineT,
  showGrid,
  showBasis,
  showSubspaces,
  overlayType,
  darkMode,
  onCommitBasisDrag,
}: Canvas2DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Camera state: pan (world center) & scale (pixels per unit)
  const [view, setView] = useState({ cx: 1.0, cy: 1.0, scale: 58 });
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });
  const [hoverTip, setHoverTip] = useState<HoverTip | null>(null);
  const [dragBasis, setDragBasis] = useState<{
    which: 'e1' | 'e2';
    e1: [number, number];
    e2: [number, number];
    b: [number, number];
  } | null>(null);
  const panRef = useRef<{ startX: number; startY: number; cx: number; cy: number } | null>(null);

  const stepMatrices = useMemo(
    () => (evaluation ? evaluation.steps.map((s) => s.matrix) : []),
    [evaluation],
  );

  // Active 3x3 homogeneous matrix (either live-dragged basis or timeline-interpolated)
  const activeM = useMemo(() => {
    if (dragBasis) {
      return buildAffine2DFromBasis(dragBasis.e1, dragBasis.e2, dragBasis.b);
    }
    if (!evaluation) {
      return [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ];
    }
    if (stepMatrices.length === 0 || timelineT >= stepMatrices.length - 1e-4) {
      return evaluation.M;
    }
    return interpolatePipelineAtT(stepMatrices, 2, timelineT);
  }, [dragBasis, evaluation, stepMatrices, timelineT]);

  const liveTransformedD = useMemo(() => {
    if (!evaluation) return null;
    return applyHomMatrix(activeM, evaluation.D_original);
  }, [activeM, evaluation]);

  const worldToScreen = (wx: number, wy: number, width: number, height: number): [number, number] => [
    width / 2 + (wx - view.cx) * view.scale,
    height / 2 - (wy - view.cy) * view.scale,
  ];

  const screenToWorld = (sx: number, sy: number, width: number, height: number): [number, number] => [
    (sx - width / 2) / view.scale + view.cx,
    -(sy - height / 2) / view.scale + view.cy,
  ];

  // Observe container resize once on mount instead of recreating per frame/pan/zoom
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const updateSize = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(300, Math.round(rect.width));
      const height = Math.max(380, Math.round(rect.height));
      setCanvasSize((prev) =>
        prev.width === width && prev.height === height ? prev : { width, height },
      );
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(container);
    return () => ro.disconnect();
  }, []);

  // Draw 60fps HTML5 Canvas batched via requestAnimationFrame
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const draw = () => {
      const rect =
        canvasSize.width > 0 && canvasSize.height > 0
          ? canvasSize
          : container.getBoundingClientRect();
      const width = Math.max(300, rect.width);
      const height = Math.max(380, rect.height);
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.scale(dpr, dpr);

      // Background
      ctx.fillStyle = darkMode ? '#0f172a' : '#ffffff';
      ctx.fillRect(0, 0, width, height);

      const toS = (x: number, y: number) => worldToScreen(x, y, width, height);

      // Base Cartesian Grid
      const [minX, maxY] = screenToWorld(0, 0, width, height);
      const [maxX, minY] = screenToWorld(width, height, width, height);
      const startX = Math.floor(minX) - 1;
      const endX = Math.ceil(maxX) + 1;
      const startY = Math.floor(minY) - 1;
      const endY = Math.ceil(maxY) + 1;

      ctx.lineWidth = 1;
      ctx.strokeStyle = darkMode ? 'rgba(51, 65, 85, 0.5)' : '#e2e8f0';
      ctx.beginPath();
      for (let x = startX; x <= endX; x++) {
        const [sx] = toS(x, 0);
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, height);
      }
      for (let y = startY; y <= endY; y++) {
        const [, sy] = toS(0, y);
        ctx.moveTo(0, sy);
        ctx.lineTo(width, sy);
      }
      ctx.stroke();

      // Axes
      const [ox, oy] = toS(0, 0);
      ctx.strokeStyle = darkMode ? '#475569' : '#94a3b8';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, oy);
      ctx.lineTo(width, oy);
      ctx.moveTo(ox, 0);
      ctx.lineTo(ox, height);
      ctx.stroke();

      // Axis ticks
      ctx.fillStyle = darkMode ? '#94a3b8' : '#64748b';
      ctx.font = '11px Inter, system-ui, sans-serif';
      for (let x = startX; x <= endX; x++) {
        if (x === 0) continue;
        const [sx] = toS(x, 0);
        ctx.fillText(String(x), sx + 3, Math.min(height - 6, Math.max(14, oy + 13)));
      }
      for (let y = startY; y <= endY; y++) {
        if (y === 0) continue;
        const [, sy] = toS(0, y);
        ctx.fillText(String(y), Math.min(width - 22, Math.max(6, ox + 5)), sy - 3);
      }

      // Deforming coordinate grid (transformed by activeM)
      if (showGrid) {
        const ext = 6;
        ctx.strokeStyle = darkMode ? 'rgba(59, 130, 246, 0.25)' : 'rgba(37, 99, 235, 0.18)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let c = -ext; c <= ext; c++) {
          const vLine = applyHomMatrix(activeM, [
            [c, c],
            [-ext, ext],
            [1, 1],
          ]);
          const [vx1, vy1] = toS(vLine[0][0], vLine[1][0]);
          const [vx2, vy2] = toS(vLine[0][1], vLine[1][1]);
          ctx.moveTo(vx1, vy1);
          ctx.lineTo(vx2, vy2);

          const hLine = applyHomMatrix(activeM, [
            [-ext, ext],
            [c, c],
            [1, 1],
          ]);
          const [hx1, hy1] = toS(hLine[0][0], hLine[1][0]);
          const [hx2, hy2] = toS(hLine[0][1], hLine[1][1]);
          ctx.moveTo(hx1, hy1);
          ctx.lineTo(hx2, hy2);
        }
        ctx.stroke();
      }

      // Shaded transformed unit square [0, 1]^2 (linear block A)
      const e1: [number, number] = [activeM[0][0], activeM[1][0]];
      const e2: [number, number] = [activeM[0][1], activeM[1][1]];
      if (showBasis) {
        const p0 = toS(0, 0);
        const p1 = toS(e1[0], e1[1]);
        const p12 = toS(e1[0] + e2[0], e1[1] + e2[1]);
        const p2 = toS(e2[0], e2[1]);
        ctx.fillStyle = darkMode ? 'rgba(59, 130, 246, 0.14)' : 'rgba(37, 99, 235, 0.10)';
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.lineTo(p12[0], p12[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.closePath();
        ctx.fill();
      }

      // Subspaces Col(A) & Nul(A) when rank < 2
      if (showSubspaces && evaluation) {
        const { rank, nullity, col_basis, nul_basis } = evaluation.diagnostics;
        const drawInfiniteLine = (vec: number[], color: string, dash: number[], label: string) => {
          const len = Math.hypot(vec[0], vec[1]);
          if (len < 1e-9) return;
          const ux = (vec[0] / len) * 20;
          const uy = (vec[1] / len) * 20;
          const [x1, y1] = toS(-ux, -uy);
          const [x2, y2] = toS(ux, uy);
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.5;
          ctx.setLineDash(dash);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          ctx.setLineDash([]);
          const [lx, ly] = toS((vec[0] / len) * 3.5, (vec[1] / len) * 3.5);
          ctx.fillStyle = color;
          ctx.font = 'bold 11px Inter, system-ui, sans-serif';
          ctx.fillText(label, lx + 6, ly - 6);
          ctx.restore();
        };

        if (rank === 1 && col_basis.length > 0) {
          drawInfiniteLine(col_basis[0], '#d97706', [8, 4, 2, 4], 'Col(A)');
        }
        if (nullity === 1 && nul_basis.length > 0) {
          drawInfiniteLine(nul_basis[0], '#dc2626', [4, 4], 'Nul(A) → 0');
        }
      }

      // Wireframe helper
      const drawWireframe = (
        D: number[][],
        edges: [number, number][],
        color: string,
        lineWidth: number,
        dash: number[] = [],
      ) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.setLineDash(dash);
        ctx.beginPath();
        for (const [u, v] of edges) {
          const [x1, y1] = toS(D[0][u], D[1][u]);
          const [x2, y2] = toS(D[0][v], D[1][v]);
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
        }
        ctx.stroke();
        ctx.restore();
      };

      if (evaluation && liveTransformedD) {
        const edges = evaluation.shape.edges;
        // Original D (muted slate dashed)
        drawWireframe(
          evaluation.D_original,
          edges,
          darkMode ? '#64748b' : '#94a3b8',
          2,
          [6, 5],
        );

        // Transformed MD (crisp primary blue solid)
        drawWireframe(liveTransformedD, edges, '#2563eb', 3);

        // Optional Amber Overlay (Inverse Undo or Reversed Order)
        if (overlayType === 'inverse' && evaluation.undo?.is_invertible && evaluation.undo.D_restored) {
          drawWireframe(evaluation.undo.D_restored, edges, '#f97316', 3, [3, 4]);
        } else if (overlayType === 'reversed' && evaluation.D_reversed) {
          drawWireframe(evaluation.D_reversed, edges, '#f97316', 3, [4, 4]);
        }

        // Transformed Vertex dots
        const nVerts = liveTransformedD[0]?.length ?? 0;
        for (let j = 0; j < nVerts; j++) {
          const [vx, vy] = toS(liveTransformedD[0][j], liveTransformedD[1][j]);
          ctx.beginPath();
          ctx.arc(vx, vy, 4, 0, Math.PI * 2);
          ctx.fillStyle = '#2563eb';
          ctx.fill();
          ctx.strokeStyle = darkMode ? '#0f172a' : '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }

      // Draggable Basis Vector Handles T(e1) & T(e2)
      if (showBasis) {
        const drawBasisArrow = (vec: [number, number], color: string, label: string) => {
          const [sx0, sy0] = toS(0, 0);
          const [sx1, sy1] = toS(vec[0], vec[1]);
          ctx.save();
          ctx.strokeStyle = color;
          ctx.fillStyle = color;
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(sx0, sy0);
          ctx.lineTo(sx1, sy1);
          ctx.stroke();

          // Arrowhead
          const ang = Math.atan2(sy1 - sy0, sx1 - sx0);
          const head = 11;
          ctx.beginPath();
          ctx.moveTo(sx1, sy1);
          ctx.lineTo(sx1 - head * Math.cos(ang - 0.4), sy1 - head * Math.sin(ang - 0.4));
          ctx.lineTo(sx1 - head * Math.cos(ang + 0.4), sy1 - head * Math.sin(ang + 0.4));
          ctx.closePath();
          ctx.fill();

          // Draggable ring handle
          ctx.beginPath();
          ctx.arc(sx1, sy1, 7, 0, Math.PI * 2);
          ctx.fillStyle = darkMode ? '#0f172a' : '#ffffff';
          ctx.fill();
          ctx.lineWidth = 2.5;
          ctx.strokeStyle = color;
          ctx.stroke();

          ctx.fillStyle = color;
          ctx.font = 'bold 12px Inter, system-ui, sans-serif';
          ctx.fillText(label, sx1 + 10, sy1 - 8);
          ctx.restore();
        };

        drawBasisArrow(e1, '#ef4444', 'T(e₁)');
        drawBasisArrow(e2, '#10b981', 'T(e₂)');
      }

      ctx.restore();
    };

    const rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [
    activeM,
    canvasSize,
    darkMode,
    evaluation,
    liveTransformedD,
    overlayType,
    showBasis,
    showGrid,
    showSubspaces,
    view,
  ]);

  // Pointer interactions: drag basis handles, pan canvas, hover tooltips
  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (showBasis) {
      const e1: [number, number] = [activeM[0][0], activeM[1][0]];
      const e2: [number, number] = [activeM[0][1], activeM[1][1]];
      const b: [number, number] = [activeM[0][2], activeM[1][2]];
      const [e1x, e1y] = worldToScreen(e1[0], e1[1], rect.width, rect.height);
      const [e2x, e2y] = worldToScreen(e2[0], e2[1], rect.width, rect.height);
      if (Math.hypot(mx - e1x, my - e1y) <= 14) {
        setDragBasis({ which: 'e1', e1, e2, b });
        return;
      }
      if (Math.hypot(mx - e2x, my - e2y) <= 14) {
        setDragBasis({ which: 'e2', e1, e2, b });
        return;
      }
    }

    panRef.current = { startX: e.clientX, startY: e.clientY, cx: view.cx, cy: view.cy };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragBasis) {
      const [wx, wy] = screenToWorld(mx, my, rect.width, rect.height);
      const snapped: [number, number] = [
        Math.round(wx * 20) / 20,
        Math.round(wy * 20) / 20,
      ];
      setDragBasis((prev) =>
        prev
          ? {
              ...prev,
              e1: prev.which === 'e1' ? snapped : prev.e1,
              e2: prev.which === 'e2' ? snapped : prev.e2,
            }
          : null,
      );
      return;
    }

    if (panRef.current) {
      const dx = (e.clientX - panRef.current.startX) / view.scale;
      const dy = (e.clientY - panRef.current.startY) / view.scale;
      setView((v) => ({ ...v, cx: panRef.current!.cx - dx, cy: panRef.current!.cy + dy }));
      return;
    }

    // Vertex hover tooltip
    if (evaluation && liveTransformedD) {
      const nVerts = liveTransformedD[0]?.length ?? 0;
      let found: HoverTip | null = null;
      for (let j = 0; j < nVerts; j++) {
        const wx = liveTransformedD[0][j];
        const wy = liveTransformedD[1][j];
        const [vx, vy] = worldToScreen(wx, wy, rect.width, rect.height);
        if (Math.hypot(mx - vx, my - vy) <= 10) {
          found = {
            x: vx,
            y: vy,
            label: evaluation.shape.vertex_labels[j] ?? `v${j + 1}`,
            wx,
            wy,
          };
          break;
        }
      }
      setHoverTip(found);
    }
  };

  const handleMouseUp = () => {
    if (dragBasis) {
      onCommitBasisDrag(dragBasis.e1, dragBasis.e2, dragBasis.b);
      setDragBasis(null);
    }
    panRef.current = null;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.1 : 0.9;
    setView((v) => ({ ...v, scale: Math.max(16, Math.min(180, v.scale * factor)) }));
  };

  return (
    <div className="flex flex-col gap-2">
      <div
        ref={containerRef}
        className="relative w-full h-[460px] rounded-lg border border-slate-200 dark:border-slate-700 overflow-hidden select-none"
      >
        <canvas
          ref={canvasRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onWheel={handleWheel}
          className={`w-full h-full block ${dragBasis ? 'cursor-grabbing' : 'cursor-grab'}`}
        />

        {/* Reset View Button */}
        <button
          type="button"
          onClick={() => setView({ cx: 1.0, cy: 1.0, scale: 58 })}
          className="absolute top-2.5 right-2.5 inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium rounded-md bg-white/90 dark:bg-slate-800/90 border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-200 shadow-sm hover:bg-slate-100 dark:hover:bg-slate-700"
          title="Reset pan & zoom"
        >
          <Maximize2 className="w-3 h-3" />
          Reset View
        </button>

        {/* Dragging hint */}
        {showBasis && (
          <div className="absolute top-2.5 left-2.5 px-2 py-1 rounded-md bg-white/85 dark:bg-slate-900/85 border border-slate-200/80 dark:border-slate-700/80 text-[11px] text-slate-500 dark:text-slate-300 pointer-events-none">
            Drag <span className="font-semibold text-red-500">T(e₁)</span> or{' '}
            <span className="font-semibold text-emerald-500">T(e₂)</span> handles · Scroll to zoom
          </div>
        )}

        {/* Vertex Hover Tooltip */}
        {hoverTip && (
          <div
            className="absolute pointer-events-none px-2 py-1 rounded bg-slate-900 text-white text-[11px] font-mono shadow-lg -translate-x-1/2 -translate-y-full"
            style={{ left: hoverTip.x, top: hoverTip.y - 8 }}
          >
            {hoverTip.label}: ({hoverTip.wx.toFixed(2)}, {hoverTip.wy.toFixed(2)})
          </div>
        )}
      </div>

      {/* Zero-Overlap Legend Bar Below Canvas */}
      <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-1.5 text-xs text-slate-600 dark:text-slate-300 pt-0.5">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-4 h-0.5 border-t-2 border-dashed border-slate-400" /> Original (D)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-4 h-0.5 bg-blue-600" /> Transformed (MD)
        </span>
        {overlayType === 'inverse' && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 border-t-2 border-dotted border-orange-500" /> Restored M⁻¹(MD)
          </span>
        )}
        {overlayType === 'reversed' && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 border-t-2 border-dashed border-orange-500" /> Reversed Order (M_rev D)
          </span>
        )}
        {showBasis && (
          <>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-red-500" /> T(e₁)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-emerald-500" /> T(e₂)
            </span>
          </>
        )}
      </div>
    </div>
  );
}
