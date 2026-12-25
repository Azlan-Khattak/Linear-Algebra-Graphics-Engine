import { CheckCircle2, Maximize2, XCircle } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useHighlight } from '../context/HighlightContext';
import type {
  EvaluateResponse,
  IterateResponse,
  NonlinearCompareResponse,
} from '../types/linearAlgebra';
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
  showLinComb: boolean;
  pivotPinEnabled: boolean;
  pivotPoint: [number, number];
  onChangePivotPoint: (pt: [number, number]) => void;
  iterateData: IterateResponse | null;
  nonlinearData: NonlinearCompareResponse | null;
  overlayType: 'none' | 'inverse' | 'reversed';
  darkMode: boolean;
  resetViewTrigger: number;
  onCommitBasisDrag: (e1: [number, number], e2: [number, number], b: [number, number]) => void;
  onRegisterCanvas?: (el: HTMLCanvasElement | null) => void;
}

interface HoverTip {
  x: number;
  y: number;
  label: string;
  wx: number;
  wy: number;
}

// Colorblind-safe Okabe-Ito palette
const PALETTE = {
  e1: '#D55E00', // Vermilion
  e2: '#009E73', // Teal
  mesh: '#0072B2', // Blue
  targetB: '#CC79A7', // Purple
  overlay: '#E69F00', // Amber
  inconsistent: '#DC2626',
  colSpace: '#D97706',
  nulSpace: '#DC2626',
};

/** Solve 2x2 A c = b strictly via elementary row reduction (zero determinants). */
function solve2x2RowReduction(
  a11: number,
  a12: number,
  a21: number,
  a22: number,
  b1: number,
  b2: number,
): { status: 'unique'; c1: number; c2: number } | { status: 'singular' } {
  let r0 = [a11, a12, b1];
  let r1 = [a21, a22, b2];
  // Partial pivoting on col 0
  if (Math.abs(r1[0]) > Math.abs(r0[0])) {
    const tmp = r0;
    r0 = r1;
    r1 = tmp;
  }
  if (Math.abs(r0[0]) < 1e-9) {
    return { status: 'singular' };
  }
  const f = r1[0] / r0[0];
  r1 = [0, r1[1] - f * r0[1], r1[2] - f * r0[2]];
  if (Math.abs(r1[1]) < 1e-9) {
    return { status: 'singular' };
  }
  const c2 = r1[2] / r1[1];
  const c1 = (r0[2] - r0[1] * c2) / r0[0];
  return { status: 'unique', c1, c2 };
}

export function Canvas2D({
  evaluation,
  timelineT,
  showGrid,
  showBasis,
  showSubspaces,
  showLinComb,
  pivotPinEnabled,
  pivotPoint,
  onChangePivotPoint,
  iterateData,
  nonlinearData,
  overlayType,
  darkMode,
  resetViewTrigger,
  onCommitBasisDrag,
  onRegisterCanvas,
}: Canvas2DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { highlight, setHighlight } = useHighlight();

  // Camera state
  const [view, setView] = useState({ cx: 1.0, cy: 1.0, scale: 58 });
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });
  const [hoverTip, setHoverTip] = useState<HoverTip | null>(null);
  const [shiftSnapActive, setShiftSnapActive] = useState(false);

  // Interactive Linear Combination target b & free-variable slider t
  const [targetB, setTargetB] = useState<[number, number]>([2.0, 1.5]);
  const [freeT, setFreeT] = useState(0.0);

  // Active drag state
  const [dragTarget, setDragTarget] = useState<
    | { kind: 'e1' | 'e2'; e1: [number, number]; e2: [number, number]; b: [number, number] }
    | { kind: 'targetB' }
    | { kind: 'pivot' }
    | null
  >(null);
  const panRef = useRef<{ startX: number; startY: number; cx: number; cy: number } | null>(null);

  useEffect(() => {
    onRegisterCanvas?.(canvasRef.current);
    return () => onRegisterCanvas?.(null);
  }, [onRegisterCanvas]);

  useEffect(() => {
    if (resetViewTrigger > 0) {
      setView({ cx: 1.0, cy: 1.0, scale: 58 });
    }
  }, [resetViewTrigger]);

  const stepMatrices = useMemo(
    () => (evaluation ? evaluation.steps.map((s) => s.matrix) : []),
    [evaluation],
  );

  // Active 3x3 homogeneous matrix
  const activeM = useMemo(() => {
    if (dragTarget && (dragTarget.kind === 'e1' || dragTarget.kind === 'e2')) {
      return buildAffine2DFromBasis(dragTarget.e1, dragTarget.e2, dragTarget.b);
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
  }, [dragTarget, evaluation, stepMatrices, timelineT]);

  const liveTransformedD = useMemo(() => {
    if (!evaluation) return null;
    return applyHomMatrix(activeM, evaluation.D_original);
  }, [activeM, evaluation]);

  // Linear combination analysis for active A = [a1 a2] and targetB
  const linCombInfo = useMemo(() => {
    const a1: [number, number] = [activeM[0][0], activeM[1][0]];
    const a2: [number, number] = [activeM[0][1], activeM[1][1]];
    const sol = solve2x2RowReduction(a1[0], a2[0], a1[1], a2[1], targetB[0], targetB[1]);
    if (sol.status === 'unique') {
      return {
        status: 'unique' as const,
        c1: sol.c1,
        c2: sol.c2,
        a1,
        a2,
      };
    }

    // Singular case (rank 1 or 0)
    const colBasis = evaluation?.diagnostics.col_basis ?? [];
    const nulBasis = evaluation?.diagnostics.nul_basis ?? [];
    const rank = evaluation?.diagnostics.rank ?? 0;

    if (rank === 1 && colBasis.length > 0) {
      const colVec = colBasis[0];
      // Find scalar multiplier k along colVec via dominant coordinate (no dot product)
      const domIdx = Math.abs(colVec[0]) >= Math.abs(colVec[1]) ? 0 : 1;
      const k = Math.abs(colVec[domIdx]) > 1e-9 ? targetB[domIdx] / colVec[domIdx] : 0;
      const closest: [number, number] = [k * colVec[0], k * colVec[1]];
      const dist = Math.max(Math.abs(targetB[0] - closest[0]), Math.abs(targetB[1] - closest[1]));
      const onCol = dist <= 0.18;

      // Particular solution p: if col_basis[0] is col 0 (pivot_cols[0] == 0), p = [k, 0], else [0, k]
      const pivotCol = evaluation?.diagnostics.pivot_cols[0] ?? 0;
      const particular: [number, number] = pivotCol === 0 ? [k, 0] : [0, k];
      const vh: [number, number] =
        nulBasis.length > 0 ? [nulBasis[0][0], nulBasis[0][1]] : [0, 1];
      const w: [number, number] = [particular[0] + freeT * vh[0], particular[1] + freeT * vh[1]];
      const Aw: [number, number] = [
        a1[0] * w[0] + a2[0] * w[1],
        a1[1] * w[0] + a2[1] * w[1],
      ];

      return {
        status: onCol ? ('infinite' as const) : ('inconsistent' as const),
        a1,
        a2,
        k,
        closest,
        particular,
        vh,
        w,
        Aw,
      };
    }

    const isZeroB = Math.max(Math.abs(targetB[0]), Math.abs(targetB[1])) <= 0.18;
    return {
      status: isZeroB ? ('infinite' as const) : ('inconsistent' as const),
      a1,
      a2,
      k: 0,
      closest: [0, 0] as [number, number],
      particular: [0, 0] as [number, number],
      vh: [1, 0] as [number, number],
      w: [freeT, 0] as [number, number],
      Aw: [0, 0] as [number, number],
    };
  }, [activeM, targetB, evaluation, freeT]);

  const worldToScreen = (
    wx: number,
    wy: number,
    width: number,
    height: number,
  ): [number, number] => [
    width / 2 + (wx - view.cx) * view.scale,
    height / 2 - (wy - view.cy) * view.scale,
  ];

  const screenToWorld = (
    sx: number,
    sy: number,
    width: number,
    height: number,
  ): [number, number] => [
    (sx - width / 2) / view.scale + view.cx,
    -(sy - height / 2) / view.scale + view.cy,
  ];

  // Observe container resize once on mount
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
      if (
        canvas.width !== Math.round(width * dpr) ||
        canvas.height !== Math.round(height * dpr)
      ) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.scale(dpr, dpr);

      ctx.fillStyle = darkMode ? '#0f172a' : '#ffffff';
      ctx.fillRect(0, 0, width, height);

      const toS = (x: number, y: number) => worldToScreen(x, y, width, height);

      // Helper for crisp arrows
      const drawArrow = (
        x0: number,
        y0: number,
        x1: number,
        y1: number,
        color: string,
        lineWidth: number,
        dash: number[] = [],
        alpha = 1.0,
      ) => {
        const [sx0, sy0] = toS(x0, y0);
        const [sx1, sy1] = toS(x1, y1);
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(sx0, sy0);
        ctx.lineTo(sx1, sy1);
        ctx.stroke();
        ctx.setLineDash([]);
        const len = Math.hypot(sx1 - sx0, sy1 - sy0);
        if (len > 4) {
          const ang = Math.atan2(sy1 - sy0, sx1 - sx0);
          const head = Math.max(9, lineWidth * 3.2);
          ctx.beginPath();
          ctx.moveTo(sx1, sy1);
          ctx.lineTo(sx1 - head * Math.cos(ang - 0.38), sy1 - head * Math.sin(ang - 0.38));
          ctx.lineTo(sx1 - head * Math.cos(ang + 0.38), sy1 - head * Math.sin(ang + 0.38));
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      };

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

      // Deforming coordinate grid
      if (showGrid && !nonlinearData) {
        const ext = 6;
        ctx.strokeStyle = darkMode ? 'rgba(0, 114, 178, 0.28)' : 'rgba(0, 114, 178, 0.18)';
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

      // Non-linear comparison overlay (Sec 1.8)
      if (nonlinearData) {
        ctx.save();
        ctx.strokeStyle = darkMode ? 'rgba(204, 121, 167, 0.45)' : 'rgba(204, 121, 167, 0.48)';
        ctx.lineWidth = 1.4;
        for (const poly of nonlinearData.grid_lines) {
          ctx.beginPath();
          poly.forEach(([px, py], idx) => {
            const [sx, sy] = toS(px, py);
            if (idx === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          });
          ctx.stroke();
        }
        // Mapped parametric line segment (1-t)p + tq
        ctx.strokeStyle = PALETTE.overlay;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        nonlinearData.segment_mapped.forEach(([px, py], idx) => {
          const [sx, sy] = toS(px, py);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();

        // Broken parallelogram vectors: T(u), T(v), T(u+v) vs T(u)+T(v)
        drawArrow(0, 0, nonlinearData.T_u[0], nonlinearData.T_u[1], PALETTE.e1, 2.2);
        drawArrow(0, 0, nonlinearData.T_v[0], nonlinearData.T_v[1], PALETTE.e2, 2.2);
        drawArrow(
          0,
          0,
          nonlinearData.T_u_plus_v[0],
          nonlinearData.T_u_plus_v[1],
          PALETTE.targetB,
          2.6,
        );
        drawArrow(
          0,
          0,
          nonlinearData.T_u_add_T_v[0],
          nonlinearData.T_u_add_T_v[1],
          PALETTE.inconsistent,
          2.4,
          [5, 4],
        );
        // Shifted origin dot T(0)
        const [t0x, t0y] = toS(nonlinearData.origin_image[0], nonlinearData.origin_image[1]);
        ctx.beginPath();
        ctx.arc(t0x, t0y, 6, 0, Math.PI * 2);
        ctx.fillStyle = nonlinearData.preserves_origin ? PALETTE.e2 : PALETTE.inconsistent;
        ctx.fill();
        ctx.font = 'bold 11px Inter, system-ui, sans-serif';
        ctx.fillText('T(0)', t0x + 8, t0y - 6);
        const [tuvx, tuvy] = toS(nonlinearData.T_u_plus_v[0], nonlinearData.T_u_plus_v[1]);
        ctx.fillStyle = PALETTE.targetB;
        ctx.fillText('T(u+v)', tuvx + 7, tuvy - 5);
        const [tatx, taty] = toS(nonlinearData.T_u_add_T_v[0], nonlinearData.T_u_add_T_v[1]);
        ctx.fillStyle = PALETTE.inconsistent;
        ctx.fillText('T(u)+T(v)', tatx + 7, taty + 13);
        ctx.restore();
      }

      // Linear Combination Mode oblique column grid (Sec 1.3-1.5)
      const e1: [number, number] = [activeM[0][0], activeM[1][0]];
      const e2: [number, number] = [activeM[0][1], activeM[1][1]];
      const bTrans: [number, number] = [activeM[0][2], activeM[1][2]];

      if (showLinComb) {
        const ext = 5;
        ctx.save();
        ctx.strokeStyle = darkMode ? 'rgba(204, 121, 167, 0.28)' : 'rgba(204, 121, 167, 0.26)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let c = -ext; c <= ext; c++) {
          const [x1, y1] = toS(c * e1[0] - ext * e2[0], c * e1[1] - ext * e2[1]);
          const [x2, y2] = toS(c * e1[0] + ext * e2[0], c * e1[1] + ext * e2[1]);
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);

          const [hx1, hy1] = toS(-ext * e1[0] + c * e2[0], -ext * e1[1] + c * e2[1]);
          const [hx2, hy2] = toS(ext * e1[0] + c * e2[0], ext * e1[1] + c * e2[1]);
          ctx.moveTo(hx1, hy1);
          ctx.lineTo(hx2, hy2);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Shaded transformed unit square [0, 1]^2 (linear block A)
      if (showBasis) {
        const p0 = toS(0, 0);
        const p1 = toS(e1[0], e1[1]);
        const p12 = toS(e1[0] + e2[0], e1[1] + e2[1]);
        const p2 = toS(e2[0], e2[1]);
        ctx.fillStyle = darkMode ? 'rgba(0, 114, 178, 0.16)' : 'rgba(0, 114, 178, 0.10)';
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.lineTo(p12[0], p12[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.closePath();
        ctx.fill();
      }

      // Subspaces Col(A) & Nul(A) when rank < 2
      if ((showSubspaces || showLinComb) && evaluation) {
        const { rank, nullity, col_basis, nul_basis } = evaluation.diagnostics;
        const drawInfiniteLine = (
          vec: number[],
          color: string,
          dash: number[],
          label: string,
          offset: [number, number] = [0, 0],
        ) => {
          const len = Math.hypot(vec[0], vec[1]);
          if (len < 1e-9) return;
          const ux = (vec[0] / len) * 20;
          const uy = (vec[1] / len) * 20;
          const [x1, y1] = toS(offset[0] - ux, offset[1] - uy);
          const [x2, y2] = toS(offset[0] + ux, offset[1] + uy);
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.4;
          ctx.setLineDash(dash);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          ctx.setLineDash([]);
          const [lx, ly] = toS(offset[0] + (vec[0] / len) * 3.4, offset[1] + (vec[1] / len) * 3.4);
          ctx.fillStyle = color;
          ctx.font = 'bold 11px Inter, system-ui, sans-serif';
          ctx.fillText(label, lx + 6, ly - 6);
          ctx.restore();
        };

        if (rank === 1 && col_basis.length > 0) {
          drawInfiniteLine(col_basis[0], PALETTE.colSpace, [8, 4, 2, 4], 'Col(A)');
        }
        if (nullity === 1 && nul_basis.length > 0) {
          drawInfiniteLine(nul_basis[0], PALETTE.nulSpace, [4, 4], 'Nul(A) → 0');
          // Translated solution line p + t*v_h when in Linear Combination infinite mode
          if (showLinComb && linCombInfo.status === 'infinite') {
            drawInfiniteLine(
              linCombInfo.vh,
              PALETTE.e2,
              [6, 3],
              'p + Nul(A)',
              linCombInfo.particular,
            );
            const [wx, wy] = toS(linCombInfo.w[0], linCombInfo.w[1]);
            ctx.beginPath();
            ctx.arc(wx, wy, 6, 0, Math.PI * 2);
            ctx.fillStyle = PALETTE.e2;
            ctx.fill();
            ctx.font = 'bold 11px Inter, system-ui, sans-serif';
            ctx.fillText('w(t)', wx + 8, wy - 6);
          }
        }
      }

      // Wireframe helper
      const drawWireframe = (
        D: number[][],
        edges: [number, number][],
        color: string,
        lineWidth: number,
        dash: number[] = [],
        alpha = 1.0,
      ) => {
        ctx.save();
        ctx.globalAlpha = alpha;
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

      // Matrix Powers / Iteration Trail (M^k)
      if (iterateData && iterateData.frames.length > 1) {
        const total = iterateData.frames.length - 1;
        iterateData.frames.forEach((frame, idx) => {
          if (idx === 0) return;
          const alpha = 0.14 + (0.65 * idx) / total;
          drawWireframe(frame.vertices, iterateData.edges, PALETTE.mesh, 1.8, [], alpha);
        });
        // Vertex orbit paths
        ctx.save();
        ctx.strokeStyle = darkMode ? 'rgba(230, 159, 0, 0.45)' : 'rgba(230, 159, 0, 0.55)';
        ctx.lineWidth = 1.2;
        ctx.setLineDash([3, 3]);
        for (const orbit of iterateData.orbits) {
          ctx.beginPath();
          orbit.forEach((pt, i) => {
            const [sx, sy] = toS(pt[0], pt[1]);
            if (i === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          });
          ctx.stroke();
        }
        // Equilibrium ray for Sec 1.10 Migration
        const eq = iterateData.equilibrium?.normalized_steady_state;
        if (eq && eq.length >= 2) {
          const [ex0, ey0] = toS(0, 0);
          const [ex1, ey1] = toS(eq[0] * 6, eq[1] * 6);
          ctx.setLineDash([6, 3]);
          ctx.strokeStyle = PALETTE.e2;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(ex0, ey0);
          ctx.lineTo(ex1, ey1);
          ctx.stroke();
          ctx.fillStyle = PALETTE.e2;
          ctx.font = 'bold 11px Inter, system-ui, sans-serif';
          ctx.fillText(`Equilibrium Span{[${eq[0].toFixed(3)}, ${eq[1].toFixed(3)}]ᵀ}`, ex1 + 6, ey1);
        }
        ctx.restore();
      }

      if (evaluation && liveTransformedD) {
        const edges = evaluation.shape.edges;
        drawWireframe(
          evaluation.D_original,
          edges,
          darkMode ? '#64748b' : '#94a3b8',
          2,
          [6, 5],
        );

        drawWireframe(liveTransformedD, edges, PALETTE.mesh, 3);

        if (overlayType === 'inverse' && evaluation.undo?.is_invertible && evaluation.undo.D_restored) {
          drawWireframe(evaluation.undo.D_restored, edges, PALETTE.overlay, 3, [3, 4]);
        } else if (overlayType === 'reversed' && evaluation.D_reversed) {
          drawWireframe(evaluation.D_reversed, edges, PALETTE.overlay, 3, [4, 4]);
        }

        // Transformed vertex dots + bidirectional vertex highlight pulse
        const nVerts = liveTransformedD[0]?.length ?? 0;
        const hiVert = highlight?.kind === 'vertex' ? highlight.index : null;
        for (let j = 0; j < nVerts; j++) {
          const [vx, vy] = toS(liveTransformedD[0][j], liveTransformedD[1][j]);
          const isHi = hiVert === j;
          if (isHi) {
            ctx.beginPath();
            ctx.arc(vx, vy, 11, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(230, 159, 0, 0.35)';
            ctx.fill();
            ctx.strokeStyle = PALETTE.overlay;
            ctx.lineWidth = 2;
            ctx.stroke();
          }
          ctx.beginPath();
          ctx.arc(vx, vy, isHi ? 5.5 : 4, 0, Math.PI * 2);
          ctx.fillStyle = isHi ? PALETTE.overlay : PALETTE.mesh;
          ctx.fill();
          ctx.strokeStyle = darkMode ? '#0f172a' : '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }

      // Linear Combination target vector b + parallelogram component arrows
      if (showLinComb) {
        if (linCombInfo.status === 'unique') {
          const c1a1: [number, number] = [
            linCombInfo.c1 * linCombInfo.a1[0],
            linCombInfo.c1 * linCombInfo.a1[1],
          ];
          const c2a2: [number, number] = [
            linCombInfo.c2 * linCombInfo.a2[0],
            linCombInfo.c2 * linCombInfo.a2[1],
          ];
          drawArrow(0, 0, c1a1[0], c1a1[1], PALETTE.e1, 2.2, [5, 4], 0.85);
          drawArrow(c1a1[0], c1a1[1], targetB[0], targetB[1], PALETTE.e2, 2.2, [5, 4], 0.85);
          drawArrow(0, 0, c2a2[0], c2a2[1], PALETTE.e2, 1.4, [3, 4], 0.4);
          drawArrow(c2a2[0], c2a2[1], targetB[0], targetB[1], PALETTE.e1, 1.4, [3, 4], 0.4);
        }

        const isInc = linCombInfo.status === 'inconsistent';
        drawArrow(
          0,
          0,
          targetB[0],
          targetB[1],
          isInc ? PALETTE.inconsistent : PALETTE.targetB,
          3,
          isInc ? [6, 4] : [],
        );

        // Diamond handle for target b
        const [bx, by] = toS(targetB[0], targetB[1]);
        ctx.save();
        ctx.translate(bx, by);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = darkMode ? '#0f172a' : '#ffffff';
        ctx.strokeStyle = isInc ? PALETTE.inconsistent : PALETTE.targetB;
        ctx.lineWidth = 2.5;
        ctx.fillRect(-6, -6, 12, 12);
        ctx.strokeRect(-6, -6, 12, 12);
        ctx.restore();

        ctx.fillStyle = isInc ? PALETTE.inconsistent : PALETTE.targetB;
        ctx.font = 'bold 12px Inter, system-ui, sans-serif';
        ctx.fillText(isInc ? 'b ∉ Col(A)' : 'b', bx + 11, by - 8);
      }

      // Translation vector b (when highlighted in Matrix Inspector)
      const colHi = highlight?.kind === 'column' ? highlight.col : null;
      if (colHi === 'b' && (Math.abs(bTrans[0]) > 1e-6 || Math.abs(bTrans[1]) > 1e-6)) {
        drawArrow(0, 0, bTrans[0], bTrans[1], PALETTE.targetB, 4.2, [6, 3], 1.0);
        const [bx, by] = toS(bTrans[0], bTrans[1]);
        ctx.fillStyle = PALETTE.targetB;
        ctx.font = 'bold 12px Inter, system-ui, sans-serif';
        ctx.fillText('b (shift)', bx + 9, by - 8);
      }

      // Draggable Basis Vector Handles T(e1) & T(e2) with bidirectional cross-highlighting
      if (showBasis) {
        const drawBasisHandle = (
          vec: [number, number],
          color: string,
          label: string,
          colIdx: 0 | 1,
        ) => {
          const isHi = colHi === colIdx;
          const isDimmed = colHi !== null && colHi !== colIdx;
          const alpha = isDimmed ? 0.35 : 1.0;
          const lw = isHi ? 4.8 : 3.0;
          drawArrow(0, 0, vec[0], vec[1], color, lw, [], alpha);

          const [sx1, sy1] = toS(vec[0], vec[1]);
          ctx.save();
          ctx.globalAlpha = alpha;
          if (isHi) {
            ctx.beginPath();
            ctx.arc(sx1, sy1, 13, 0, Math.PI * 2);
            ctx.fillStyle = `${color}33`;
            ctx.fill();
          }
          ctx.beginPath();
          ctx.arc(sx1, sy1, isHi ? 8 : 7, 0, Math.PI * 2);
          ctx.fillStyle = darkMode ? '#0f172a' : '#ffffff';
          ctx.fill();
          ctx.lineWidth = isHi ? 3 : 2.5;
          ctx.strokeStyle = color;
          ctx.stroke();

          ctx.fillStyle = color;
          ctx.font = 'bold 12px Inter, system-ui, sans-serif';
          ctx.fillText(label, sx1 + 10, sy1 - 8);
          ctx.restore();
        };

        drawBasisHandle(e1, PALETTE.e1, 'T(e₁)', 0);
        drawBasisHandle(e2, PALETTE.e2, 'T(e₂)', 1);
      }

      // Draggable Pivot Pin crosshair p
      if (pivotPinEnabled) {
        const [px, py] = toS(pivotPoint[0], pivotPoint[1]);
        ctx.save();
        ctx.strokeStyle = PALETTE.overlay;
        ctx.fillStyle = PALETTE.overlay;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(px, py, 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(px - 14, py);
        ctx.lineTo(px + 14, py);
        ctx.moveTo(px, py - 14);
        ctx.lineTo(px, py + 14);
        ctx.stroke();
        ctx.font = 'bold 11px Inter, system-ui, sans-serif';
        ctx.fillText(`p (${pivotPoint[0].toFixed(1)}, ${pivotPoint[1].toFixed(1)})`, px + 13, py - 10);
        ctx.restore();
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
    highlight,
    iterateData,
    linCombInfo,
    liveTransformedD,
    nonlinearData,
    overlayType,
    pivotPinEnabled,
    pivotPoint,
    showBasis,
    showGrid,
    showLinComb,
    showSubspaces,
    targetB,
    view,
  ]);

  const snapCoord = (wx: number, wy: number, shiftKey: boolean): [number, number] => {
    if (shiftKey) {
      return [Math.round(wx * 2) / 2, Math.round(wy * 2) / 2];
    }
    return [Math.round(wx * 20) / 20, Math.round(wy * 20) / 20];
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (pivotPinEnabled) {
      const [px, py] = worldToScreen(pivotPoint[0], pivotPoint[1], rect.width, rect.height);
      if (Math.hypot(mx - px, my - py) <= 16) {
        setDragTarget({ kind: 'pivot' });
        return;
      }
    }

    if (showLinComb) {
      const [bx, by] = worldToScreen(targetB[0], targetB[1], rect.width, rect.height);
      if (Math.hypot(mx - bx, my - by) <= 16) {
        setDragTarget({ kind: 'targetB' });
        return;
      }
    }

    if (showBasis) {
      const e1: [number, number] = [activeM[0][0], activeM[1][0]];
      const e2: [number, number] = [activeM[0][1], activeM[1][1]];
      const b: [number, number] = [activeM[0][2], activeM[1][2]];
      const [e1x, e1y] = worldToScreen(e1[0], e1[1], rect.width, rect.height);
      const [e2x, e2y] = worldToScreen(e2[0], e2[1], rect.width, rect.height);
      if (Math.hypot(mx - e1x, my - e1y) <= 15) {
        setDragTarget({ kind: 'e1', e1, e2, b });
        return;
      }
      if (Math.hypot(mx - e2x, my - e2y) <= 15) {
        setDragTarget({ kind: 'e2', e1, e2, b });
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

    if (dragTarget) {
      setShiftSnapActive(e.shiftKey);
      const [wx, wy] = screenToWorld(mx, my, rect.width, rect.height);
      const snapped = snapCoord(wx, wy, e.shiftKey);
      if (dragTarget.kind === 'pivot') {
        onChangePivotPoint(snapped);
      } else if (dragTarget.kind === 'targetB') {
        setTargetB(snapped);
      } else {
        setDragTarget((prev) =>
          prev && (prev.kind === 'e1' || prev.kind === 'e2')
            ? {
                ...prev,
                e1: prev.kind === 'e1' ? snapped : prev.e1,
                e2: prev.kind === 'e2' ? snapped : prev.e2,
              }
            : prev,
        );
      }
      return;
    }

    if (panRef.current) {
      const dx = (e.clientX - panRef.current.startX) / view.scale;
      const dy = (e.clientY - panRef.current.startY) / view.scale;
      setView((v) => ({ ...v, cx: panRef.current!.cx - dx, cy: panRef.current!.cy + dy }));
      return;
    }

    // Hover detection for basis vectors (bidirectional cross-highlight)
    if (showBasis) {
      const e1: [number, number] = [activeM[0][0], activeM[1][0]];
      const e2: [number, number] = [activeM[0][1], activeM[1][1]];
      const [e1x, e1y] = worldToScreen(e1[0], e1[1], rect.width, rect.height);
      const [e2x, e2y] = worldToScreen(e2[0], e2[1], rect.width, rect.height);
      if (Math.hypot(mx - e1x, my - e1y) <= 14) {
        setHighlight({ kind: 'column', col: 0 });
        setHoverTip({ x: e1x, y: e1y, label: 'Col 1 · T(e₁)', wx: e1[0], wy: e1[1] });
        return;
      }
      if (Math.hypot(mx - e2x, my - e2y) <= 14) {
        setHighlight({ kind: 'column', col: 1 });
        setHoverTip({ x: e2x, y: e2y, label: 'Col 2 · T(e₂)', wx: e2[0], wy: e2[1] });
        return;
      }
    }

    // Vertex hover tooltip
    if (evaluation && liveTransformedD) {
      const nVerts = liveTransformedD[0]?.length ?? 0;
      let found: HoverTip | null = null;
      let foundIdx: number | null = null;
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
          foundIdx = j;
          break;
        }
      }
      setHoverTip(found);
      if (foundIdx !== null) {
        setHighlight({ kind: 'vertex', index: foundIdx });
      } else if (highlight !== null) {
        setHighlight(null);
      }
    }
  };

  const handleMouseUp = () => {
    if (dragTarget && (dragTarget.kind === 'e1' || dragTarget.kind === 'e2')) {
      onCommitBasisDrag(dragTarget.e1, dragTarget.e2, dragTarget.b);
    }
    setDragTarget(null);
    setShiftSnapActive(false);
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
          onMouseLeave={() => {
            handleMouseUp();
            setHoverTip(null);
            setHighlight(null);
          }}
          onWheel={handleWheel}
          className={`w-full h-full block ${dragTarget ? 'cursor-grabbing' : 'cursor-grab'}`}
        />

        {/* Reset View & Shift Snap Indicator */}
        <div className="absolute top-2.5 right-2.5 flex items-center gap-1.5">
          {shiftSnapActive && (
            <span className="px-2 py-1 text-[11px] font-mono font-semibold rounded-md bg-blue-600 text-white shadow">
              Snap: 0.5
            </span>
          )}
          <button
            type="button"
            onClick={() => setView({ cx: 1.0, cy: 1.0, scale: 58 })}
            className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium rounded-md bg-white/90 dark:bg-slate-800/90 border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-200 shadow-sm hover:bg-slate-100 dark:hover:bg-slate-700"
            title="Reset pan & zoom (R)"
          >
            <Maximize2 className="w-3 h-3" />
            Reset View
          </button>
        </div>

        {/* Dragging hint */}
        {showBasis && !showLinComb && !nonlinearData && (
          <div className="absolute top-2.5 left-2.5 px-2 py-1 rounded-md bg-white/85 dark:bg-slate-900/85 border border-slate-200/80 dark:border-slate-700/80 text-[11px] text-slate-500 dark:text-slate-300 pointer-events-none">
            Drag <span style={{ color: PALETTE.e1 }} className="font-semibold">T(e₁)</span> or{' '}
            <span style={{ color: PALETTE.e2 }} className="font-semibold">T(e₂)</span> · Hold{' '}
            <kbd className="px-1 rounded bg-slate-200/80 dark:bg-slate-700 text-[10px]">Shift</kbd> to snap 0.5
          </div>
        )}

        {/* Live Linear Combination Equation Pill (Sec 1.3-1.5) */}
        {showLinComb && (
          <div className="absolute top-2.5 left-2.5 max-w-[72%] rounded-lg bg-white/95 dark:bg-slate-900/95 border border-slate-200 dark:border-slate-700 px-3 py-2 text-xs shadow-md space-y-1.5">
            {linCombInfo.status === 'unique' ? (
              <div className="font-mono text-[11px]">
                <span style={{ color: PALETTE.e1 }} className="font-bold">
                  {linCombInfo.c1.toFixed(2)}·a₁
                </span>{' '}
                +{' '}
                <span style={{ color: PALETTE.e2 }} className="font-bold">
                  {linCombInfo.c2.toFixed(2)}·a₂
                </span>{' '}
                ={' '}
                <span style={{ color: PALETTE.targetB }} className="font-bold">
                  b ({targetB[0].toFixed(2)}, {targetB[1].toFixed(2)})
                </span>
              </div>
            ) : linCombInfo.status === 'inconsistent' ? (
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-rose-600 dark:text-rose-400">
                  Inconsistent: b ∉ Col(A)
                </span>
                <button
                  type="button"
                  onClick={() => setTargetB([Number(linCombInfo.closest[0].toFixed(2)), Number(linCombInfo.closest[1].toFixed(2))])}
                  className="px-2 py-0.5 rounded bg-blue-600 hover:bg-blue-700 text-white text-[10px] font-semibold"
                >
                  Snap b onto Col(A)
                </button>
              </div>
            ) : (
              <div className="space-y-1">
                <div className="text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
                  Infinite Solutions: w(t) = p + t·vₕ (Aw = b locked!)
                </div>
                <div className="flex items-center gap-2 text-[11px]">
                  <span className="font-mono">t = {freeT.toFixed(2)}</span>
                  <input
                    type="range"
                    min={-3}
                    max={3}
                    step={0.1}
                    value={freeT}
                    onChange={(e) => setFreeT(Number(e.target.value))}
                    className="w-28 accent-emerald-600"
                  />
                  <span className="font-mono text-slate-500">
                    w = ({linCombInfo.w[0].toFixed(2)}, {linCombInfo.w[1].toFixed(2)})
                  </span>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Live Non-Linear Axiom Verdicts Overlay (Sec 1.8) */}
        {nonlinearData && (
          <div className="absolute bottom-2.5 left-2.5 right-2.5 rounded-lg bg-white/95 dark:bg-slate-900/95 border border-slate-200 dark:border-slate-700 px-3 py-2 text-[11px] shadow-md flex flex-wrap items-center justify-between gap-2">
            <span className="font-bold text-slate-800 dark:text-slate-100">
              {nonlinearData.label} (Sec 1.8):
            </span>
            <div className="flex flex-wrap items-center gap-2">
              {[
                { label: 'T(0) = 0', ok: nonlinearData.preserves_origin },
                { label: 'T(u+v) = T(u)+T(v)', ok: nonlinearData.preserves_additivity },
                { label: 'T(cu) = cT(u)', ok: nonlinearData.preserves_scaling },
                { label: 'Lines Preserved', ok: nonlinearData.preserves_segments },
              ].map((b) => (
                <span
                  key={b.label}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-semibold ${
                    b.ok
                      ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300'
                      : 'bg-rose-100 text-rose-800 dark:bg-rose-950/70 dark:text-rose-300'
                  }`}
                >
                  {b.ok ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                  {b.label}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Hover Tooltip */}
        {hoverTip && (
          <div
            className="absolute pointer-events-none px-2 py-1 rounded bg-slate-900 text-white text-[11px] font-mono shadow-lg -translate-x-1/2 -translate-y-full"
            style={{ left: hoverTip.x, top: hoverTip.y - 8 }}
          >
            {hoverTip.label}: ({hoverTip.wx.toFixed(2)}, {hoverTip.wy.toFixed(2)})
          </div>
        )}
      </div>

      {/* Zero-Overlap Colorblind-Safe Legend Bar Below Canvas */}
      <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-1.5 text-xs text-slate-600 dark:text-slate-300 pt-0.5">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-4 h-0.5 border-t-2 border-dashed border-slate-400" /> Original (D)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-4 h-0.5" style={{ backgroundColor: PALETTE.mesh }} /> Transformed (MD)
        </span>
        {overlayType === 'inverse' && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 border-t-2 border-dotted" style={{ borderColor: PALETTE.overlay }} /> Restored M⁻¹(MD)
          </span>
        )}
        {overlayType === 'reversed' && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 border-t-2 border-dashed" style={{ borderColor: PALETTE.overlay }} /> Reversed (M_rev D)
          </span>
        )}
        {showBasis && (
          <>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full" style={{ backgroundColor: PALETTE.e1 }} /> T(e₁)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full" style={{ backgroundColor: PALETTE.e2 }} /> T(e₂)
            </span>
          </>
        )}
        {showLinComb && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rotate-45 inline-block" style={{ backgroundColor: PALETTE.targetB }} /> Target b
          </span>
        )}
      </div>
    </div>
  );
}
