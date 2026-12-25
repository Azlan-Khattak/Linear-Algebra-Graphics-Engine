import { Grid, Line, OrbitControls } from '@react-three/drei';
import { Canvas, useThree } from '@react-three/fiber';
import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { useHighlight } from '../context/HighlightContext';
import type {
  EvaluateResponse,
  IterateResponse,
  PerspectiveInfoResponse,
  SolveResponse,
} from '../types/linearAlgebra';
import { applyHomMatrix, interpolatePipelineAtT } from '../utils/mathLocal';

interface Viewport3DProps {
  evaluation: EvaluateResponse | null;
  timelineT: number;
  showBasis: boolean;
  showSubspaces: boolean;
  solutionSet3D: SolveResponse | null;
  iterateData: IterateResponse | null;
  overlayType: 'none' | 'inverse' | 'reversed';
  darkMode: boolean;
  resetViewTrigger: number;
  onRegisterCanvas?: (el: HTMLCanvasElement | null) => void;
}

type CameraPreset = 'iso' | 'xy' | 'xz' | 'yz';

const CAMERA_PRESETS: Record<CameraPreset, [number, number, number]> = {
  iso: [5.5, 4.2, 7.5],
  xy: [0, 0.01, 10],
  xz: [0, 10, 0.01],
  yz: [10, 0.01, 0],
};

// Colorblind-safe palette matching Canvas2D
const PALETTE_3D = {
  e1: '#D55E00',
  e2: '#009E73',
  e3: '#CC79A7',
  mesh: '#0072B2',
  overlay: '#E69F00',
};

function CameraRig({
  preset,
  snapSeq,
  onRegisterCanvas,
}: {
  preset: CameraPreset;
  snapSeq: number;
  onRegisterCanvas?: (el: HTMLCanvasElement | null) => void;
}) {
  const { camera, gl } = useThree();
  const controlsRef = useRef<OrbitControlsImpl>(null);

  useEffect(() => {
    onRegisterCanvas?.(gl.domElement);
    return () => onRegisterCanvas?.(null);
  }, [gl, onRegisterCanvas]);

  useEffect(() => {
    if (snapSeq === 0) return;
    const [x, y, z] = CAMERA_PRESETS[preset];
    camera.position.set(x, y, z);
    camera.lookAt(0, 0, 0);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, [preset, snapSeq, camera]);

  return <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />;
}

function WireframeEdges({
  D,
  edges,
  color,
  dashed = false,
  opacity = 1,
}: {
  D: (number | null)[][];
  edges: [number, number][];
  color: string;
  dashed?: boolean;
  opacity?: number;
}) {
  const lineRef = useRef<THREE.LineSegments>(null);

  const geometry = useMemo(() => {
    const positions: number[] = [];
    for (const [u, v] of edges) {
      const x1 = D[0]?.[u];
      const y1 = D[1]?.[u];
      const z1 = D[2]?.[u];
      const x2 = D[0]?.[v];
      const y2 = D[1]?.[v];
      const z2 = D[2]?.[v];
      if (
        x1 === null || y1 === null || z1 === null ||
        x2 === null || y2 === null || z2 === null ||
        x1 === undefined || x2 === undefined
      ) {
        continue;
      }
      positions.push(x1, y1, z1, x2, y2, z2);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    return geo;
  }, [D, edges]);

  useEffect(() => {
    return () => {
      geometry.dispose();
    };
  }, [geometry]);

  useEffect(() => {
    if (dashed && lineRef.current) {
      lineRef.current.computeLineDistances();
    }
  }, [geometry, dashed]);

  return (
    <lineSegments ref={lineRef} geometry={geometry}>
      {dashed ? (
        <lineDashedMaterial
          color={color}
          dashSize={0.18}
          gapSize={0.12}
          transparent={opacity < 1}
          opacity={opacity}
        />
      ) : (
        <lineBasicMaterial color={color} transparent={opacity < 1} opacity={opacity} />
      )}
    </lineSegments>
  );
}

function makeSubspacePlaneGeo(
  v1: number[],
  v2: number[],
  scale: number,
  offset: [number, number, number] = [0, 0, 0],
): THREE.BufferGeometry {
  const u1 = new THREE.Vector3(v1[0], v1[1], v1[2]).normalize().multiplyScalar(scale);
  const u2 = new THREE.Vector3(v2[0], v2[1], v2[2]).normalize().multiplyScalar(scale);
  const o = new THREE.Vector3(offset[0], offset[1], offset[2]);
  const c0 = new THREE.Vector3().copy(o).sub(u1).sub(u2);
  const c1 = new THREE.Vector3().copy(o).add(u1).sub(u2);
  const c2 = new THREE.Vector3().copy(o).add(u1).add(u2);
  const c3 = new THREE.Vector3().copy(o).sub(u1).add(u2);
  const geo = new THREE.BufferGeometry();
  const verts = new Float32Array([
    c0.x, c0.y, c0.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z,
    c0.x, c0.y, c0.z, c2.x, c2.y, c2.z, c3.x, c3.y, c3.z,
  ]);
  geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  geo.computeVertexNormals();
  return geo;
}

function SubspaceOverlay3D({
  evaluation,
  solutionSet3D,
  freeT,
}: {
  evaluation: EvaluateResponse;
  solutionSet3D: SolveResponse | null;
  freeT: number;
}) {
  const { rank, nullity, col_basis, nul_basis } = evaluation.diagnostics;
  const scale = 3.2;

  const colPlaneGeo = useMemo(
    () =>
      rank === 2 && col_basis.length >= 2
        ? makeSubspacePlaneGeo(col_basis[0], col_basis[1], scale)
        : null,
    [rank, col_basis],
  );

  const nulPlaneGeo = useMemo(
    () =>
      nullity === 2 && nul_basis.length >= 2
        ? makeSubspacePlaneGeo(nul_basis[0], nul_basis[1], scale)
        : null,
    [nullity, nul_basis],
  );

  const solPlaneGeo = useMemo(() => {
    if (
      solutionSet3D?.is_consistent &&
      solutionSet3D.particular &&
      solutionSet3D.homogeneous_basis.length >= 2
    ) {
      const p = solutionSet3D.particular;
      return makeSubspacePlaneGeo(
        solutionSet3D.homogeneous_basis[0],
        solutionSet3D.homogeneous_basis[1],
        scale,
        [p[0], p[1], p[2]],
      );
    }
    return null;
  }, [solutionSet3D]);

  useEffect(() => () => colPlaneGeo?.dispose(), [colPlaneGeo]);
  useEffect(() => () => nulPlaneGeo?.dispose(), [nulPlaneGeo]);
  useEffect(() => () => solPlaneGeo?.dispose(), [solPlaneGeo]);

  const hasSolLine =
    solutionSet3D?.is_consistent &&
    solutionSet3D.particular &&
    solutionSet3D.homogeneous_basis.length === 1;
  const solP = solutionSet3D?.particular;
  const solV = solutionSet3D?.homogeneous_basis[0];
  const wPoint: [number, number, number] | null =
    solutionSet3D?.is_consistent && solP && solV
      ? [solP[0] + freeT * solV[0], solP[1] + freeT * solV[1], solP[2] + freeT * solV[2]]
      : null;

  return (
    <group>
      {rank === 1 && col_basis[0] && (
        <Line
          points={[
            [-col_basis[0][0] * scale, -col_basis[0][1] * scale, -col_basis[0][2] * scale],
            [col_basis[0][0] * scale, col_basis[0][1] * scale, col_basis[0][2] * scale],
          ]}
          color="#d97706"
          lineWidth={3}
        />
      )}
      {colPlaneGeo && (
        <mesh geometry={colPlaneGeo}>
          <meshBasicMaterial color="#f59e0b" transparent opacity={0.22} side={THREE.DoubleSide} />
        </mesh>
      )}
      {nullity === 1 && nul_basis[0] && (
        <Line
          points={[
            [-nul_basis[0][0] * scale, -nul_basis[0][1] * scale, -nul_basis[0][2] * scale],
            [nul_basis[0][0] * scale, nul_basis[0][1] * scale, nul_basis[0][2] * scale],
          ]}
          color="#dc2626"
          lineWidth={3}
          dashed
          dashSize={0.2}
          gapSize={0.12}
        />
      )}
      {nulPlaneGeo && (
        <mesh geometry={nulPlaneGeo}>
          <meshBasicMaterial color="#ef4444" transparent opacity={0.16} side={THREE.DoubleSide} />
        </mesh>
      )}

      {/* Translated parallel solution set p + Nul(A) (Sec 1.5) */}
      {hasSolLine && solP && solV && (
        <Line
          points={[
            [solP[0] - solV[0] * scale, solP[1] - solV[1] * scale, solP[2] - solV[2] * scale],
            [solP[0] + solV[0] * scale, solP[1] + solV[1] * scale, solP[2] + solV[2] * scale],
          ]}
          color="#009E73"
          lineWidth={3.5}
        />
      )}
      {solPlaneGeo && (
        <mesh geometry={solPlaneGeo}>
          <meshBasicMaterial color="#009E73" transparent opacity={0.22} side={THREE.DoubleSide} />
        </mesh>
      )}
      {wPoint && (
        <mesh position={wPoint}>
          <sphereGeometry args={[0.16, 16, 16]} />
          <meshStandardMaterial color="#009E73" />
        </mesh>
      )}
    </group>
  );
}

function PerspectiveRays({
  DTransformed,
  persp,
}: {
  DTransformed: number[][];
  persp: PerspectiveInfoResponse;
}) {
  const geometry = useMemo(() => {
    const positions: number[] = [];
    const invalidSet = new Set(persp.invalid_vertex_indices);
    const xs = DTransformed[0] ?? [];
    for (let j = 0; j < xs.length; j++) {
      if (invalidSet.has(j)) continue;
      const tx = xs[j];
      const ty = DTransformed[1][j];
      const tz = DTransformed[2][j];
      const px = persp.projected_hom[0][j];
      const py = persp.projected_hom[1][j];
      if (px === null || py === null) continue;
      const endX = tz < 0 ? tx : px;
      const endY = tz < 0 ? ty : py;
      const endZ = tz < 0 ? tz : 0;
      positions.push(0, 0, persp.d, endX, endY, endZ);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    return geo;
  }, [DTransformed, persp]);

  useEffect(() => () => geometry.dispose(), [geometry]);

  return (
    <lineSegments geometry={geometry}>
      <lineBasicMaterial color="#fb923c" transparent opacity={0.45} />
    </lineSegments>
  );
}

function PerspectiveCameraScreen2D({
  persp,
  edges,
  darkMode,
}: {
  persp: PerspectiveInfoResponse;
  edges: [number, number][];
  darkMode: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const width = 340;
    const height = 280;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = darkMode ? '#0f172a' : '#ffffff';
    ctx.fillRect(0, 0, width, height);

    const xs = persp.projected_2d[0].filter((v): v is number => v !== null);
    const ys = persp.projected_2d[1].filter((v): v is number => v !== null);
    const maxAbs = Math.max(2.0, ...xs.map(Math.abs), ...ys.map(Math.abs)) * 1.25;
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

    ctx.strokeStyle = PALETTE_3D.overlay;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (const [u, v] of edges) {
      const x1 = persp.projected_2d[0][u];
      const y1 = persp.projected_2d[1][u];
      const x2 = persp.projected_2d[0][v];
      const y2 = persp.projected_2d[1][v];
      if (x1 === null || y1 === null || x2 === null || y2 === null) continue;
      const [sx1, sy1] = toS(x1, y1);
      const [sx2, sy2] = toS(x2, y2);
      ctx.moveTo(sx1, sy1);
      ctx.lineTo(sx2, sy2);
    }
    ctx.stroke();

    for (let j = 0; j < persp.projected_2d[0].length; j++) {
      const x = persp.projected_2d[0][j];
      const y = persp.projected_2d[1][j];
      if (x === null || y === null) continue;
      const [sx, sy] = toS(x, y);
      ctx.beginPath();
      ctx.arc(sx, sy, 3, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE_3D.overlay;
      ctx.fill();
    }

    ctx.restore();
  }, [darkMode, edges, persp]);

  return (
    <div
      data-testid="camera-screen-2d"
      className="rounded-lg border border-orange-200 dark:border-orange-900/60 bg-orange-50/40 dark:bg-slate-900 p-2.5 flex flex-col gap-1.5"
    >
      <div className="flex items-center justify-between text-xs">
        <span className="font-bold text-orange-700 dark:text-orange-400">
          2D Camera Screen (z = 0)
        </span>
        <span className="font-mono text-[11px] text-slate-500">d = {persp.d.toFixed(1)}</span>
      </div>
      <canvas
        ref={canvasRef}
        className="w-full h-[280px] rounded border border-slate-200 dark:border-slate-700"
      />
      <p className="text-[11px] text-slate-500 dark:text-slate-400">
        x* = x / (1 − z/d), y* = y / (1 − z/d)
      </p>
    </div>
  );
}

export function Viewport3D({
  evaluation,
  timelineT,
  showBasis,
  showSubspaces,
  solutionSet3D,
  iterateData,
  overlayType,
  darkMode,
  resetViewTrigger,
  onRegisterCanvas,
}: Viewport3DProps) {
  const { highlight } = useHighlight();
  const [camPreset, setCamPreset] = useState<CameraPreset>('iso');
  const [snapSeq, setSnapSeq] = useState(0);
  const [freeT, setFreeT] = useState(0.5);

  useEffect(() => {
    if (resetViewTrigger > 0) {
      setCamPreset('iso');
      setSnapSeq((s) => s + 1);
    }
  }, [resetViewTrigger]);

  const snapCamera = (preset: CameraPreset) => {
    setCamPreset(preset);
    setSnapSeq((s) => s + 1);
  };

  const stepMatrices = useMemo(
    () => (evaluation ? evaluation.steps.map((s) => s.matrix) : []),
    [evaluation],
  );

  const activeM = useMemo(() => {
    if (!evaluation) {
      return [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ];
    }
    if (stepMatrices.length === 0 || timelineT >= stepMatrices.length - 1e-4) {
      return evaluation.M;
    }
    return interpolatePipelineAtT(stepMatrices, 3, timelineT);
  }, [evaluation, stepMatrices, timelineT]);

  const liveTransformedD = useMemo(() => {
    if (!evaluation) return null;
    return applyHomMatrix(activeM, evaluation.D_original);
  }, [activeM, evaluation]);

  const persp = evaluation?.perspective ?? null;
  const colHi = highlight?.kind === 'column' ? highlight.col : null;
  const hiVertIdx = highlight?.kind === 'vertex' ? highlight.index : null;
  const hasFreeSolution3D = Boolean(
    solutionSet3D?.is_consistent &&
      solutionSet3D.particular &&
      solutionSet3D.homogeneous_basis.length > 0,
  );

  return (
    <div className="flex flex-col gap-2">
      <div className={`grid gap-3 ${persp ? 'grid-cols-1 xl:grid-cols-12' : 'grid-cols-1'}`}>
        <div
          className={`relative h-[460px] rounded-lg border border-slate-200 dark:border-slate-700 overflow-hidden ${
            persp ? 'xl:col-span-8' : 'col-span-1'
          }`}
        >
          <Canvas
            camera={{ position: [5.5, 4.2, 7.5], fov: 45 }}
            gl={{ preserveDrawingBuffer: true }}
          >
            <color attach="background" args={[darkMode ? '#0f172a' : '#f8fafc']} />
            <ambientLight intensity={0.8} />
            <directionalLight position={[6, 8, 6]} intensity={0.7} />
            <CameraRig
              preset={camPreset}
              snapSeq={snapSeq}
              onRegisterCanvas={onRegisterCanvas}
            />
            <Grid
              args={[14, 14]}
              position={[0, -2.0, 0]}
              cellColor={darkMode ? '#1e293b' : '#cbd5e1'}
              sectionColor={darkMode ? '#334155' : '#94a3b8'}
              fadeDistance={24}
            />
            <axesHelper args={[3.5]} />

            {evaluation && liveTransformedD && (
              <>
                {!persp && (
                  <WireframeEdges
                    D={evaluation.D_original}
                    edges={evaluation.shape.edges}
                    color={darkMode ? '#64748b' : '#94a3b8'}
                    dashed
                  />
                )}

                <WireframeEdges
                  D={liveTransformedD}
                  edges={evaluation.shape.edges}
                  color={PALETTE_3D.mesh}
                />

                {/* 3D Matrix Powers Trail */}
                {iterateData &&
                  iterateData.frames.slice(1).map((frame, i) => (
                    <WireframeEdges
                      key={`iter3d-${frame.power}`}
                      D={frame.vertices}
                      edges={iterateData.edges}
                      color={PALETTE_3D.mesh}
                      opacity={0.18 + (0.55 * (i + 1)) / Math.max(1, iterateData.frames.length - 1)}
                    />
                  ))}

                {/* Highlighted Vertex Sphere Pulse */}
                {hiVertIdx !== null && liveTransformedD[0][hiVertIdx] !== undefined && (
                  <mesh
                    position={[
                      liveTransformedD[0][hiVertIdx],
                      liveTransformedD[1][hiVertIdx],
                      liveTransformedD[2][hiVertIdx],
                    ]}
                  >
                    <sphereGeometry args={[0.18, 16, 16]} />
                    <meshStandardMaterial color={PALETTE_3D.overlay} />
                  </mesh>
                )}

                {overlayType === 'inverse' &&
                  evaluation.undo?.is_invertible &&
                  evaluation.undo.D_restored && (
                    <WireframeEdges
                      D={evaluation.undo.D_restored}
                      edges={evaluation.shape.edges}
                      color={PALETTE_3D.overlay}
                      dashed
                    />
                  )}
                {overlayType === 'reversed' && evaluation.D_reversed && (
                  <WireframeEdges
                    D={evaluation.D_reversed}
                    edges={evaluation.shape.edges}
                    color={PALETTE_3D.overlay}
                    dashed
                  />
                )}

                {/* 3D Basis Vectors with bidirectional hover emphasis */}
                {showBasis && (
                  <group>
                    <Line
                      points={[
                        [0, 0, 0],
                        [activeM[0][0], activeM[1][0], activeM[2][0]],
                      ]}
                      color={PALETTE_3D.e1}
                      lineWidth={colHi === 0 ? 6 : 3.5}
                      transparent
                      opacity={colHi !== null && colHi !== 0 ? 0.35 : 1}
                    />
                    <Line
                      points={[
                        [0, 0, 0],
                        [activeM[0][1], activeM[1][1], activeM[2][1]],
                      ]}
                      color={PALETTE_3D.e2}
                      lineWidth={colHi === 1 ? 6 : 3.5}
                      transparent
                      opacity={colHi !== null && colHi !== 1 ? 0.35 : 1}
                    />
                    <Line
                      points={[
                        [0, 0, 0],
                        [activeM[0][2], activeM[1][2], activeM[2][2]],
                      ]}
                      color={PALETTE_3D.e3}
                      lineWidth={colHi === 2 ? 6 : 3.5}
                      transparent
                      opacity={colHi !== null && colHi !== 2 ? 0.35 : 1}
                    />
                  </group>
                )}

                {/* Translation vector highlight */}
                {colHi === 'b' && (
                  <Line
                    points={[
                      [0, 0, 0],
                      [activeM[0][3], activeM[1][3], activeM[2][3]],
                    ]}
                    color={PALETTE_3D.overlay}
                    lineWidth={5}
                    dashed
                    dashSize={0.2}
                    gapSize={0.1}
                  />
                )}

                {(showSubspaces || hasFreeSolution3D) && (
                  <SubspaceOverlay3D
                    evaluation={evaluation}
                    solutionSet3D={solutionSet3D}
                    freeT={freeT}
                  />
                )}

                {persp && (
                  <group>
                    <mesh position={[0, 0, persp.d]}>
                      <octahedronGeometry args={[0.24, 0]} />
                      <meshStandardMaterial color="#ef4444" />
                    </mesh>

                    <mesh position={[0, 0, 0]}>
                      <planeGeometry args={[6.5, 6.5]} />
                      <meshBasicMaterial
                        color="#94a3b8"
                        transparent
                        opacity={0.16}
                        side={THREE.DoubleSide}
                      />
                    </mesh>

                    {[
                      [-3.25, -3.25],
                      [3.25, -3.25],
                      [3.25, 3.25],
                      [-3.25, 3.25],
                    ].map(([fx, fy], i) => (
                      <Line
                        key={`frust-${i}`}
                        points={[
                          [0, 0, persp.d],
                          [fx, fy, 0],
                        ]}
                        color="#94a3b8"
                        lineWidth={1}
                        dashed
                        dashSize={0.2}
                        gapSize={0.2}
                      />
                    ))}

                    <WireframeEdges
                      D={persp.projected_hom}
                      edges={evaluation.shape.edges}
                      color={PALETTE_3D.overlay}
                    />
                    <PerspectiveRays DTransformed={evaluation.D_transformed} persp={persp} />
                  </group>
                )}
              </>
            )}
          </Canvas>

          {/* Compact Floating Camera Snap Controls (Top-Left, Zero Overlap) */}
          <div className="absolute top-2.5 left-2.5 z-10 flex items-center gap-1 rounded-lg bg-white/90 dark:bg-slate-900/90 border border-slate-200 dark:border-slate-700 p-1 shadow-sm">
            {(
              [
                ['xy', 'XY'],
                ['xz', 'XZ'],
                ['yz', 'YZ'],
                ['iso', 'Iso'],
              ] as Array<[CameraPreset, string]>
            ).map(([p, lbl]) => (
              <button
                key={p}
                type="button"
                onClick={() => snapCamera(p)}
                className={`px-2 py-0.5 text-[11px] font-semibold rounded transition ${
                  camPreset === p
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                {lbl}
              </button>
            ))}
            <button
              type="button"
              onClick={() => snapCamera('iso')}
              className="px-2 py-0.5 text-[11px] font-medium rounded text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 border-l border-slate-200 dark:border-slate-700 ml-0.5"
              title="Reset 3D camera (R)"
            >
              Reset
            </button>
          </div>

          {/* Live 3D Parallel Solution-Set Free-Variable Slider */}
          {hasFreeSolution3D && (
            <div className="absolute bottom-2.5 left-2.5 z-10 rounded-lg bg-white/95 dark:bg-slate-900/95 border border-emerald-300 dark:border-emerald-800 px-3 py-1.5 text-xs shadow flex items-center gap-2.5">
              <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                p + t·vₕ (Parallel to Nul A)
              </span>
              <input
                type="range"
                min={-2.5}
                max={2.5}
                step={0.1}
                value={freeT}
                onChange={(e) => setFreeT(Number(e.target.value))}
                className="w-28 accent-emerald-600"
              />
              <span className="font-mono text-[11px]">t = {freeT.toFixed(1)}</span>
            </div>
          )}
        </div>

        {/* Split-Screen 2D Camera Screen View */}
        {persp && evaluation && (
          <div className="xl:col-span-4 flex flex-col justify-between gap-2">
            <PerspectiveCameraScreen2D
              persp={persp}
              edges={evaluation.shape.edges}
              darkMode={darkMode}
            />
            {!persp.all_valid && (
              <div className="rounded-lg border border-rose-300 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/40 px-3 py-2 text-xs text-rose-700 dark:text-rose-300">
                Clipping warning: {persp.invalid_vertex_indices.length} vertex/vertices have z ≥ d ={' '}
                {persp.d}. Increase Camera Distance d.
              </div>
            )}
          </div>
        )}
      </div>

      {/* Zero-Overlap Legend Bar */}
      <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-1.5 text-xs text-slate-600 dark:text-slate-300 pt-0.5">
        {!persp && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 border-t-2 border-dashed border-slate-400" /> Original (D)
          </span>
        )}
        <span className="inline-flex items-center gap-1.5">
          <span className="w-4 h-0.5" style={{ backgroundColor: PALETTE_3D.mesh }} /> Transformed (MD)
        </span>
        {persp && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5" style={{ backgroundColor: PALETTE_3D.overlay }} /> Perspective Shadow (z = 0)
          </span>
        )}
        {hasFreeSolution3D && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 bg-emerald-600" /> Solution Set p + Nul(A)
          </span>
        )}
      </div>
    </div>
  );
}
