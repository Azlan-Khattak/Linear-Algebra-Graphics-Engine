import { Grid, Line, OrbitControls } from '@react-three/drei';
import { Canvas } from '@react-three/fiber';
import { CheckCircle2, XCircle } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { apiClient } from '../api/client';
import type { RectangularResponse } from '../types/linearAlgebra';
import { MathBlock } from './MathBlock';

interface RectangularViewProps {
  darkMode: boolean;
  onError?: (msg: string) => void;
}

type RectMode = '3x2' | '2x3';

const RECT_PRESETS: Record<
  RectMode,
  Array<{ label: string; A: number[][]; targetB: number[] }>
> = {
  '3x2': [
    {
      label: 'Tilted Plane (1-to-1, Rank 2)',
      A: [
        [1, 0],
        [0, 1],
        [0.6, 0.5],
      ],
      targetB: [1, 1, 1.1],
    },
    {
      label: 'Off-Plane Target b (b ∉ Col A)',
      A: [
        [1, 0],
        [0, 1],
        [0, 0],
      ],
      targetB: [1, 1, 1.5],
    },
    {
      label: 'Rank-1 Line Collapse (Not 1-to-1)',
      A: [
        [1, 2],
        [0.5, 1],
        [0.5, 1],
      ],
      targetB: [2, 1, 1],
    },
  ],
  '2x3': [
    {
      label: 'Oblique Projection (Onto, Rank 2)',
      A: [
        [1, 0, 0.7],
        [0, 1, -0.5],
      ],
      targetB: [0.5, 0.5],
    },
    {
      label: 'Drop Z-Coord (Onto, Nul = z-axis)',
      A: [
        [1, 0, 0],
        [0, 1, 0],
      ],
      targetB: [1, 0.5],
    },
    {
      label: 'Rank-1 Line Projection (Not Onto)',
      A: [
        [1, 2, -1],
        [0.5, 1, -0.5],
      ],
      targetB: [1, 0.5],
    },
  ],
};

function RectCanvas2D({
  vertices,
  edges,
  highlightPt,
  title,
  color,
  darkMode,
}: {
  vertices: number[][];
  edges: [number, number][];
  highlightPt?: number[] | null;
  title: string;
  color: string;
  darkMode: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (vertices.length < 2) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const width = 400;
    const height = 320;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = darkMode ? '#0f172a' : '#ffffff';
    ctx.fillRect(0, 0, width, height);

    const xs = [...(vertices[0] ?? []), highlightPt?.[0] ?? 0];
    const ys = [...(vertices[1] ?? []), highlightPt?.[1] ?? 0];
    const maxAbs = Math.max(2.5, ...xs.map(Math.abs), ...ys.map(Math.abs)) * 1.25;
    const scale = Math.min(width, height) / (2 * maxAbs);
    const toS = (x: number, y: number): [number, number] => [
      width / 2 + x * scale,
      height / 2 - y * scale,
    ];

    ctx.strokeStyle = darkMode ? '#334155' : '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.moveTo(width / 2, 0);
    ctx.lineTo(width / 2, height);
    ctx.stroke();

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (const [u, v] of edges) {
      const [x1, y1] = toS(vertices[0][u], vertices[1][u]);
      const [x2, y2] = toS(vertices[0][v], vertices[1][v]);
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
    }
    ctx.stroke();

    if (highlightPt && highlightPt.length >= 2) {
      const [hx, hy] = toS(highlightPt[0], highlightPt[1]);
      ctx.beginPath();
      ctx.arc(hx, hy, 6, 0, Math.PI * 2);
      ctx.fillStyle = '#CC79A7';
      ctx.fill();
      ctx.font = 'bold 11px Inter, system-ui, sans-serif';
      ctx.fillText(`b (${highlightPt[0].toFixed(2)}, ${highlightPt[1].toFixed(2)})`, hx + 9, hy - 6);
    }

    ctx.restore();
  }, [vertices, edges, highlightPt, color, darkMode]);

  return (
    <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2.5 flex flex-col gap-1.5">
      <div className="text-xs font-bold text-slate-700 dark:text-slate-200">{title}</div>
      <canvas
        ref={canvasRef}
        className="w-full h-[320px] rounded border border-slate-200 dark:border-slate-800"
      />
    </div>
  );
}

function RectWireframe3D({
  D,
  edges,
  color,
}: {
  D: number[][];
  edges: [number, number][];
  color: string;
}) {
  const geo = useMemo(() => {
    const pos: number[] = [];
    if (D.length >= 3) {
      for (const [u, v] of edges) {
        const x1 = D[0]?.[u];
        const y1 = D[1]?.[u];
        const z1 = D[2]?.[u];
        const x2 = D[0]?.[v];
        const y2 = D[1]?.[v];
        const z2 = D[2]?.[v];
        if (
          x1 === undefined || y1 === undefined || z1 === undefined ||
          x2 === undefined || y2 === undefined || z2 === undefined
        ) {
          continue;
        }
        pos.push(x1, y1, z1, x2, y2, z2);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    return g;
  }, [D, edges]);

  useEffect(() => () => geo.dispose(), [geo]);

  return (
    <lineSegments geometry={geo}>
      <lineBasicMaterial color={color} />
    </lineSegments>
  );
}

function ColPlane3D({ v1, v2 }: { v1: number[]; v2: number[] }) {
  const geo = useMemo(() => {
    const u1 = new THREE.Vector3(v1[0], v1[1], v1[2]).normalize().multiplyScalar(3.5);
    const u2 = new THREE.Vector3(v2[0], v2[1], v2[2]).normalize().multiplyScalar(3.5);
    const c0 = new THREE.Vector3().sub(u1).sub(u2);
    const c1 = new THREE.Vector3().copy(u1).sub(u2);
    const c2 = new THREE.Vector3().copy(u1).add(u2);
    const c3 = new THREE.Vector3().sub(u1).add(u2);
    const g = new THREE.BufferGeometry();
    g.setAttribute(
      'position',
      new THREE.BufferAttribute(
        new Float32Array([
          c0.x, c0.y, c0.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z,
          c0.x, c0.y, c0.z, c2.x, c2.y, c2.z, c3.x, c3.y, c3.z,
        ]),
        3,
      ),
    );
    return g;
  }, [v1, v2]);

  useEffect(() => () => geo.dispose(), [geo]);

  return (
    <mesh geometry={geo}>
      <meshBasicMaterial color="#E69F00" transparent opacity={0.2} side={THREE.DoubleSide} />
    </mesh>
  );
}

export function RectangularView({ darkMode, onError }: RectangularViewProps) {
  const [mode, setMode] = useState<RectMode>('3x2');
  const [matrix, setMatrix] = useState<number[][]>(RECT_PRESETS['3x2'][0].A);
  const [targetB, setTargetB] = useState<number[]>(RECT_PRESETS['3x2'][0].targetB);
  const [fiberT, setFiberT] = useState(0.5);
  const [data, setData] = useState<RectangularResponse | null>(null);

  const switchMode = (next: RectMode) => {
    if (next === mode) return;
    setData(null);
    setMode(next);
    setMatrix(RECT_PRESETS[next][0].A);
    setTargetB(RECT_PRESETS[next][0].targetB);
  };

  useEffect(() => {
    const controller = new AbortController();
    void apiClient
      .evaluateRectangular(matrix, undefined, targetB, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setData(res);
      })
      .catch((err) => {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
          return;
        }
        onError?.(err instanceof Error ? err.message : 'Rectangular evaluation failed.');
      });
    return () => controller.abort();
  }, [matrix, targetB, onError]);

  // Only render data matching the active mode to prevent 2D/3D shape mismatch during network latency
  const activeData = data && data.mode === mode ? data : null;

  const fiberP = activeData?.fiber_particular;
  const fiberV = activeData?.fiber_directions[0];
  const fiberPoint3D: [number, number, number] | null =
    mode === '2x3' && fiberP && fiberV && fiberP.length >= 3 && fiberV.length >= 3
      ? [fiberP[0] + fiberT * fiberV[0], fiberP[1] + fiberT * fiberV[1], fiberP[2] + fiberT * fiberV[2]]
      : null;

  return (
    <div className="space-y-4">
      {/* Header Controls Card */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              Cross-Dimension Rectangular Transformations (Lay Sec 1.9, 2.8–2.9)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Explore why 3×2 maps can never be onto ℝ³ and why 2×3 maps can never be one-to-one.
            </p>
          </div>

          <div className="inline-flex rounded-lg bg-slate-100 dark:bg-slate-800 p-0.5 border border-slate-200 dark:border-slate-700">
            <button
              type="button"
              onClick={() => switchMode('3x2')}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition ${
                mode === '3x2'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-600 dark:text-slate-300'
              }`}
            >
              3×2 (ℝ² → ℝ³)
            </button>
            <button
              type="button"
              onClick={() => switchMode('2x3')}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition ${
                mode === '2x3'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-600 dark:text-slate-300'
              }`}
            >
              2×3 (ℝ³ → ℝ²)
            </button>
          </div>
        </div>

        {/* Presets + Editable Matrix + Target b */}
        <div className="flex flex-wrap items-start gap-5 pt-2 border-t border-slate-100 dark:border-slate-800">
          <div className="space-y-1.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Matrix A ({mode})
            </div>
            <div className="space-y-1">
              {matrix.map((row, r) => (
                <div key={r} className="flex gap-1.5">
                  {row.map((val, c) => (
                    <input
                      key={c}
                      type="number"
                      step={0.25}
                      value={val}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (Number.isNaN(v)) return;
                        const next = matrix.map((rr) => [...rr]);
                        next[r][c] = v;
                        setMatrix(next);
                      }}
                      className="w-16 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2 py-1 text-xs font-mono text-center"
                    />
                  ))}
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Test Target b ∈ ℝ^{mode === '3x2' ? '3' : '2'}
            </div>
            <div className="space-y-1">
              {targetB.map((val, r) => (
                <input
                  key={r}
                  type="number"
                  step={0.25}
                  value={val}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isNaN(v)) return;
                    const next = [...targetB];
                    next[r] = v;
                    setTargetB(next);
                  }}
                  className="block w-20 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2 py-1 text-xs font-mono text-center"
                />
              ))}
            </div>
          </div>

          <div className="flex-1 min-w-[220px] space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Curated Examples
            </div>
            <div className="flex flex-wrap gap-1.5">
              {RECT_PRESETS[mode].map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => {
                    setMatrix(p.A);
                    setTargetB(p.targetB);
                  }}
                  className="px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-xs font-medium hover:border-blue-400 transition"
                >
                  {p.label}
                </button>
              ))}
            </div>
            {activeData && (
              <div className="flex flex-wrap gap-2 pt-1">
                <span
                  data-testid="rect-one-to-one-badge"
                  className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                    activeData.is_one_to_one
                      ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300'
                      : 'bg-rose-100 text-rose-800 dark:bg-rose-950/70 dark:text-rose-300'
                  }`}
                >
                  {activeData.is_one_to_one ? <CheckCircle2 className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
                  One-to-One: {activeData.is_one_to_one ? 'Yes' : 'No'}
                </span>
                <span
                  data-testid="rect-onto-badge"
                  className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                    activeData.is_onto
                      ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300'
                      : 'bg-rose-100 text-rose-800 dark:bg-rose-950/70 dark:text-rose-300'
                  }`}
                >
                  {activeData.is_onto ? <CheckCircle2 className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
                  Onto: {activeData.is_onto ? 'Yes' : 'No'}
                </span>
                <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-100 text-blue-800 dark:bg-blue-950/70 dark:text-blue-300">
                  Rank {activeData.rank} · Nullity {activeData.nullity}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Loading placeholder while switching between 3x2 and 2x3 */}
      {!activeData && (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center text-xs text-slate-500 dark:text-slate-400">
          Evaluating {mode} rectangular transformation…
        </div>
      )}

      {/* Split-Screen Visual Stage */}
      {activeData && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {mode === '3x2' ? (
            <>
              <RectCanvas2D
                vertices={activeData.source_vertices}
                edges={activeData.edges}
                highlightPt={activeData.target_in_col_space ? activeData.fiber_particular : null}
                title={`Domain ℝ² · Source: ${activeData.source_shape_name}`}
                color="#0072B2"
                darkMode={darkMode}
              />
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2.5 flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold text-slate-700 dark:text-slate-200">
                    Codomain ℝ³ · Embedded Col(A) &amp; Test Point b
                  </span>
                  <span
                    className={`font-semibold ${
                      activeData.target_in_col_space ? 'text-emerald-600' : 'text-rose-600'
                    }`}
                  >
                    {activeData.target_in_col_space ? 'b ∈ Col(A)' : 'b ∉ Col(A)'}
                  </span>
                </div>
                <div className="h-[320px] rounded overflow-hidden border border-slate-200 dark:border-slate-800">
                  <Canvas camera={{ position: [4.8, 3.8, 6.2], fov: 45 }}>
                    <color attach="background" args={[darkMode ? '#0f172a' : '#f8fafc']} />
                    <ambientLight intensity={0.85} />
                    <OrbitControls makeDefault />
                    <Grid args={[10, 10]} position={[0, -2, 0]} />
                    <axesHelper args={[3]} />
                    <RectWireframe3D D={activeData.mapped_vertices} edges={activeData.edges} color="#0072B2" />
                    {activeData.col_basis.length >= 2 && (
                      <ColPlane3D v1={activeData.col_basis[0]} v2={activeData.col_basis[1]} />
                    )}
                    {activeData.target_b && activeData.target_b.length >= 3 && (
                      <mesh position={[activeData.target_b[0], activeData.target_b[1], activeData.target_b[2]]}>
                        <sphereGeometry args={[0.16, 16, 16]} />
                        <meshStandardMaterial
                          color={activeData.target_in_col_space ? '#009E73' : '#DC2626'}
                        />
                      </mesh>
                    )}
                  </Canvas>
                </div>
              </div>
            </>
          ) : (
            <>
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2.5 flex flex-col gap-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold text-slate-700 dark:text-slate-200">
                    Domain ℝ³ · Source Mesh &amp; Collapsing Fiber p + Nul(A)
                  </span>
                  {fiberV && (
                    <label className="inline-flex items-center gap-1.5 text-[11px]">
                      <span>t = {fiberT.toFixed(1)}</span>
                      <input
                        type="range"
                        min={-2.5}
                        max={2.5}
                        step={0.1}
                        value={fiberT}
                        onChange={(e) => setFiberT(Number(e.target.value))}
                        className="w-24 accent-rose-600"
                      />
                    </label>
                  )}
                </div>
                <div className="h-[320px] rounded overflow-hidden border border-slate-200 dark:border-slate-800">
                  <Canvas camera={{ position: [4.8, 3.8, 6.2], fov: 45 }}>
                    <color attach="background" args={[darkMode ? '#0f172a' : '#f8fafc']} />
                    <ambientLight intensity={0.85} />
                    <OrbitControls makeDefault />
                    <Grid args={[10, 10]} position={[0, -2, 0]} />
                    <axesHelper args={[3]} />
                    <RectWireframe3D D={activeData.source_vertices} edges={activeData.edges} color="#0072B2" />
                    {activeData.nul_basis[0] && activeData.nul_basis[0].length >= 3 && (
                      <Line
                        points={[
                          [-activeData.nul_basis[0][0] * 3, -activeData.nul_basis[0][1] * 3, -activeData.nul_basis[0][2] * 3],
                          [activeData.nul_basis[0][0] * 3, activeData.nul_basis[0][1] * 3, activeData.nul_basis[0][2] * 3],
                        ]}
                        color="#DC2626"
                        lineWidth={3}
                        dashed
                        dashSize={0.2}
                        gapSize={0.1}
                      />
                    )}
                    {fiberP && fiberV && fiberP.length >= 3 && fiberV.length >= 3 && (
                      <Line
                        points={[
                          [fiberP[0] - fiberV[0] * 3, fiberP[1] - fiberV[1] * 3, fiberP[2] - fiberV[2] * 3],
                          [fiberP[0] + fiberV[0] * 3, fiberP[1] + fiberV[1] * 3, fiberP[2] + fiberV[2] * 3],
                        ]}
                        color="#CC79A7"
                        lineWidth={3.5}
                      />
                    )}
                    {fiberPoint3D && (
                      <mesh position={fiberPoint3D}>
                        <sphereGeometry args={[0.16, 16, 16]} />
                        <meshStandardMaterial color="#CC79A7" />
                      </mesh>
                    )}
                  </Canvas>
                </div>
              </div>
              <RectCanvas2D
                vertices={activeData.mapped_vertices}
                edges={activeData.edges}
                highlightPt={activeData.target_b}
                title="Codomain ℝ² · Projected Output (Entire Fiber → Single Point b)"
                color="#E69F00"
                darkMode={darkMode}
              />
            </>
          )}
        </div>
      )}

      {/* Mathematical Breakdown Card */}
      {activeData && (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm space-y-3">
          <div className="rounded-lg bg-blue-50 dark:bg-blue-950/40 border border-blue-200 dark:border-blue-800 px-3.5 py-2.5 text-xs text-blue-900 dark:text-blue-200">
            {activeData.theorem_note}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <div className="text-xs font-semibold text-slate-500 mb-1">Matrix A &amp; RREF(A)</div>
              <MathBlock tex={`A = ${activeData.A_latex} \\sim ${activeData.rref_latex}`} />
            </div>
            <div>
              <div className="text-xs font-semibold text-slate-500 mb-1">Subspace Bases</div>
              <MathBlock
                tex={`\\mathcal{B}_{\\text{Col}} = ${activeData.col_basis_latex}, \\quad \\mathcal{B}_{\\text{Nul}} = ${activeData.nul_basis_latex}`}
              />
            </div>
            <div>
              <div className="text-xs font-semibold text-slate-500 mb-1">
                {mode === '3x2' ? 'Preimage Check Ax = b' : 'Parametric Fiber Ax = b'}
              </div>
              {activeData.target_parametric_latex && <MathBlock tex={activeData.target_parametric_latex} />}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
