import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { apiClient } from './api/client';
import { Canvas2D } from './components/Canvas2D';
import { ChallengesDrawer } from './components/ChallengesDrawer';
import { ControlSidebar } from './components/ControlSidebar';
import { MathInspector } from './components/MathInspector';
import { PipelinePanel } from './components/PipelinePanel';
import { TopBar } from './components/TopBar';
import { Viewport3D } from './components/Viewport3D';
import type {
  ChallengeInfo,
  Dimension,
  EvaluateResponse,
  PivotingMode,
  PresetInfo,
  ShapePayload,
  TraceTarget,
  TransformSpec,
} from './types/linearAlgebra';
import { decodeStateFromUrl, encodeStateToUrl } from './utils/urlState';

function uid(): string {
  return `op_${Math.random().toString(36).slice(2, 9)}`;
}

const DEFAULT_2D_STEPS: TransformSpec[] = [
  { id: uid(), type: 'shear', label: 'Shear (0.35, 0)', params: { kx: 0.35, ky: 0.0 } },
  { id: uid(), type: 'translate', label: 'Translate (1.5, 0.5)', params: { tx: 1.5, ty: 0.5 } },
];

const DEFAULT_3D_STEPS: TransformSpec[] = [
  { id: uid(), type: 'rotate_y', label: 'Rotate Y 30°', params: { angle: 30.0 } },
  { id: uid(), type: 'translate', label: 'Translate (0, 0, -1.5)', params: { tx: 0, ty: 0, tz: -1.5 } },
];

export default function App() {
  const initialUrl = useRef(decodeStateFromUrl());

  const [dim, setDim] = useState<Dimension>(initialUrl.current?.dim ?? 2);
  const [darkMode, setDarkMode] = useState(false);

  // Catalogs from FastAPI
  const [shapes2d, setShapes2d] = useState<ShapePayload[]>([]);
  const [shapes3d, setShapes3d] = useState<ShapePayload[]>([]);
  const [presets, setPresets] = useState<PresetInfo[]>([]);
  const [challenges, setChallenges] = useState<ChallengeInfo[]>([]);

  // Active workspace state
  const [shapeName2d, setShapeName2d] = useState(
    initialUrl.current?.dim === 2 && initialUrl.current.shapeName
      ? initialUrl.current.shapeName
      : "Lay's Letter N (Sec 2.7)",
  );
  const [shapeName3d, setShapeName3d] = useState(
    initialUrl.current?.dim === 3 && initialUrl.current.shapeName
      ? initialUrl.current.shapeName
      : '3D House (Lay Sec 2.7)',
  );
  const [customShape2d, setCustomShape2d] = useState<ShapePayload | null>(null);
  const [customShape3d, setCustomShape3d] = useState<ShapePayload | null>(null);

  const [steps2d, setSteps2d] = useState<TransformSpec[]>(
    initialUrl.current?.dim === 2 && initialUrl.current.steps
      ? initialUrl.current.steps
      : DEFAULT_2D_STEPS,
  );
  const [steps3d, setSteps3d] = useState<TransformSpec[]>(
    initialUrl.current?.dim === 3 && initialUrl.current.steps
      ? initialUrl.current.steps
      : DEFAULT_3D_STEPS,
  );

  // Display & Math Controls
  const [applyInverse, setApplyInverse] = useState(initialUrl.current?.applyInverse ?? false);
  const [showBasis, setShowBasis] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const [showSubspaces, setShowSubspaces] = useState(false);
  const [showPerspective, setShowPerspective] = useState(
    initialUrl.current?.showPerspective ?? false,
  );
  const [cameraD, setCameraD] = useState(initialUrl.current?.cameraD ?? 8.0);
  const [debouncedCameraD, setDebouncedCameraD] = useState(initialUrl.current?.cameraD ?? 8.0);
  const [overlaySwapped, setOverlaySwapped] = useState(initialUrl.current?.overlaySwapped ?? false);
  const [pivoting, setPivoting] = useState<PivotingMode>('partial');
  const [traceTarget, setTraceTarget] = useState<TraceTarget>('inverse_M');
  const [activeHint, setActiveHint] = useState('');

  // Evaluation payload from FastAPI
  const [evaluation, setEvaluation] = useState<EvaluateResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  // Timeline animation (60fps local tweening)
  const activeSteps = dim === 2 ? steps2d : steps3d;
  const setActiveSteps = dim === 2 ? setSteps2d : setSteps3d;
  const activeShapeName = dim === 2 ? shapeName2d : shapeName3d;
  const activeCustomShape = dim === 2 ? customShape2d : customShape3d;

  const [timelineT, setTimelineT] = useState(activeSteps.length);
  const [isPlaying, setIsPlaying] = useState(false);

  // Challenges Drawer
  const [challengesOpen, setChallengesOpen] = useState(false);
  const [solvedIds, setSolvedIds] = useState<Set<string>>(() => new Set());

  // Sync dark mode class on <html>
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  // Keep timelineT clamped to full end when steps change
  useEffect(() => {
    setTimelineT(activeSteps.length);
    setIsPlaying(false);
  }, [activeSteps.length, dim]);

  // 60fps requestAnimationFrame timeline playback
  useEffect(() => {
    if (!isPlaying || activeSteps.length === 0) return;
    let rafId = 0;
    let lastTime = performance.now();
    const maxT = activeSteps.length;

    const tick = (now: number) => {
      const dt = (now - lastTime) / 1000;
      lastTime = now;
      setTimelineT((prev) => {
        const next = prev + dt * 0.9;
        if (next >= maxT) {
          setIsPlaying(false);
          return maxT;
        }
        return next;
      });
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, activeSteps.length]);

  // Load initial catalogs
  useEffect(() => {
    void Promise.all([
      apiClient.getShapes(2),
      apiClient.getShapes(3),
      apiClient.getPresets(),
      apiClient.getChallenges(),
    ])
      .then(([s2, s3, pr, ch]) => {
        setShapes2d(s2);
        setShapes3d(s3);
        setPresets(pr);
        setChallenges(ch);
      })
      .catch((err) => {
        setApiError(err instanceof Error ? err.message : 'Failed to connect to FastAPI backend.');
      });
  }, []);

  // Lightly debounce continuous cameraD slider updates for backend evaluations
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedCameraD(cameraD);
    }, 100);
    return () => window.clearTimeout(timer);
  }, [cameraD]);

  // Evaluate pipeline via FastAPI whenever parameters change (canceling stale requests)
  useEffect(() => {
    const controller = new AbortController();
    setApiError(null);
    void apiClient
      .evaluate(
        {
          dim,
          shape_name: activeCustomShape ? undefined : activeShapeName,
          custom_shape: activeCustomShape,
          steps: activeSteps.map(({ type, label, params }) => ({ type, label, params })),
          apply_inverse: applyInverse,
          show_perspective: dim === 3 && showPerspective,
          camera_d: debouncedCameraD,
          pivoting,
          trace_target: traceTarget,
        },
        controller.signal,
      )
      .then((res) => {
        if (!controller.signal.aborted) setEvaluation(res);
      })
      .catch((err) => {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
          return;
        }
        setApiError(err instanceof Error ? err.message : 'Backend evaluation error.');
      });

    return () => {
      controller.abort();
    };
  }, [
    dim,
    activeShapeName,
    activeCustomShape,
    activeSteps,
    applyInverse,
    showPerspective,
    debouncedCameraD,
    pivoting,
    traceTarget,
  ]);

  const handleApplyPreset = (preset: PresetInfo) => {
    const newSteps: TransformSpec[] = preset.steps.map((s) => ({
      id: uid(),
      type: s.type,
      label: s.label,
      params: s.params,
    }));
    setDim(preset.dim);
    if (preset.dim === 2) {
      setCustomShape2d(null);
      setShapeName2d(preset.shape_name);
      setSteps2d(newSteps);
    } else {
      setCustomShape3d(null);
      setShapeName3d(preset.shape_name);
      setSteps3d(newSteps);
    }
    setApplyInverse(preset.apply_inverse);
    setShowPerspective(preset.show_perspective);
    setShowBasis(preset.show_basis);
    setShowGrid(preset.show_grid);
    setShowSubspaces(preset.show_subspaces);
    setOverlaySwapped(preset.overlay_swapped);
    setCameraD(preset.camera_d);
    setActiveHint(`${preset.title} (${preset.section}): ${preset.description}`);
  };

  const handleReset = () => {
    setActiveSteps([]);
    setApplyInverse(false);
    setShowPerspective(false);
    setShowSubspaces(false);
    setOverlaySwapped(false);
    setActiveHint('');
  };

  const handleAddStep = (spec: Omit<TransformSpec, 'id'>) => {
    setActiveSteps((prev) => [...prev, { ...spec, id: uid() }]);
    setActiveHint('');
  };

  const handleMoveStep = (fromIdx: number, toIdx: number) => {
    setActiveSteps((prev) => {
      if (toIdx < 0 || toIdx >= prev.length) return prev;
      const copy = [...prev];
      const [moved] = copy.splice(fromIdx, 1);
      copy.splice(toIdx, 0, moved);
      return copy;
    });
  };

  const handleRemoveStep = (idx: number) => {
    setActiveSteps((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleSwapOrder = () => {
    setActiveSteps((prev) => [...prev].reverse());
  };

  const handleCommitBasisDrag = useCallback(
    (e1: [number, number], e2: [number, number], b: [number, number]) => {
      setSteps2d([
        {
          id: uid(),
          type: 'custom',
          label: `Basis Drag [${e1[0].toFixed(2)}, ${e2[0].toFixed(2)}; ${e1[1].toFixed(2)}, ${e2[1].toFixed(2)}]`,
          params: {
            a11: e1[0],
            a12: e2[0],
            a21: e1[1],
            a22: e2[1],
            tx: b[0],
            ty: b[1],
          },
        },
      ]);
      setActiveHint(
        'Direct Basis Manipulation (Sec 1.9 Thm 10): Columns of A directly match the dragged vectors T(e₁) and T(e₂).',
      );
    },
    [],
  );

  const handleShareUrl = () => {
    const shareUrl = encodeStateToUrl({
      dim,
      shapeName: activeShapeName,
      steps: activeSteps,
      applyInverse,
      showPerspective: dim === 3 && showPerspective,
      cameraD,
      overlaySwapped,
    });
    window.history.replaceState({}, '', shareUrl);
    void navigator.clipboard?.writeText(shareUrl);
  };

  const handleTogglePlay = () => {
    if (isPlaying) {
      setIsPlaying(false);
    } else {
      if (timelineT >= activeSteps.length - 0.01) {
        setTimelineT(0);
      }
      setIsPlaying(true);
    }
  };

  const overlayType: 'none' | 'inverse' | 'reversed' =
    applyInverse && evaluation?.undo?.is_invertible
      ? 'inverse'
      : overlaySwapped && evaluation?.D_reversed && !(dim === 3 && showPerspective)
        ? 'reversed'
        : 'none';

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <TopBar
        dim={dim}
        onChangeDim={(d) => {
          setDim(d);
          setActiveHint('');
        }}
        presets={presets}
        onApplyPreset={handleApplyPreset}
        onReset={handleReset}
        onShareUrl={handleShareUrl}
        darkMode={darkMode}
        onToggleDark={() => setDarkMode((v) => !v)}
        onOpenChallenges={() => setChallengesOpen(true)}
        solvedCount={solvedIds.size}
        totalChallenges={challenges.length || 5}
        activeHint={activeHint}
      />

      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 py-4 flex flex-col lg:flex-row gap-4">
        {/* Left Sidebar */}
        <ControlSidebar
          dim={dim}
          shapes={dim === 2 ? shapes2d : shapes3d}
          selectedShapeName={activeShapeName}
          customShape={activeCustomShape}
          onSelectBuiltinShape={(name) => {
            if (dim === 2) {
              setCustomShape2d(null);
              setShapeName2d(name);
            } else {
              setCustomShape3d(null);
              setShapeName3d(name);
            }
          }}
          onSetCustomShape={(shape) => {
            if (dim === 2) setCustomShape2d(shape);
            else setCustomShape3d(shape);
          }}
          onAddStep={handleAddStep}
          applyInverse={applyInverse}
          onToggleInverse={setApplyInverse}
          showBasis={showBasis}
          onToggleBasis={setShowBasis}
          showGrid={showGrid}
          onToggleGrid={setShowGrid}
          showSubspaces={showSubspaces}
          onToggleSubspaces={setShowSubspaces}
          showPerspective={showPerspective}
          onTogglePerspective={setShowPerspective}
          cameraD={cameraD}
          onChangeCameraD={setCameraD}
        />

        {/* Main Workspace: Primary Visual Stage + Tabbed Math Inspector */}
        <div className="flex-1 min-w-0 flex flex-col gap-4">
          {apiError && (
            <div className="rounded-xl border border-rose-300 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/40 px-4 py-3 text-xs text-rose-800 dark:text-rose-200 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>
                <strong>Backend Error:</strong> {apiError} — Make sure FastAPI is running on port 8000.
              </span>
            </div>
          )}

          {/* Top Visual Stage (65% Viewport | 35% Active Pipeline) */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-8 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm flex flex-col gap-3">
              {/* Status Badge Strip */}
              <div className="flex flex-wrap items-center gap-2">
                {evaluation?.hom_is_invertible !== false ? (
                  <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-100 dark:bg-emerald-950/70 text-emerald-800 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Invertible · Full Rank ({evaluation?.diagnostics.rank ?? dim}/{dim})
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-rose-100 dark:bg-rose-950/70 text-rose-800 dark:text-rose-300 border border-rose-200 dark:border-rose-800">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    Singular · Rank Collapsed ({evaluation?.diagnostics.rank ?? 0}/{dim})
                  </span>
                )}

                <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-100 dark:bg-blue-950/70 text-blue-800 dark:text-blue-300 border border-blue-200 dark:border-blue-800">
                  {dim}D · {evaluation?.shape.name ?? activeShapeName}
                </span>

                {overlayType === 'inverse' && (
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-orange-100 dark:bg-orange-950/70 text-orange-800 dark:text-orange-300 border border-orange-200 dark:border-orange-800">
                    ↩ Inverse M⁻¹ Active
                  </span>
                )}
                {dim === 3 && showPerspective && (
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-orange-100 dark:bg-orange-950/70 text-orange-800 dark:text-orange-300 border border-orange-200 dark:border-orange-800">
                    🎥 Perspective d = {cameraD.toFixed(1)}
                  </span>
                )}
              </div>

              {/* 2D Canvas or 3D Three.js Viewport */}
              {dim === 2 ? (
                <Canvas2D
                  evaluation={evaluation}
                  timelineT={timelineT}
                  showGrid={showGrid}
                  showBasis={showBasis}
                  showSubspaces={showSubspaces}
                  overlayType={overlayType}
                  darkMode={darkMode}
                  onCommitBasisDrag={handleCommitBasisDrag}
                />
              ) : (
                <Viewport3D
                  evaluation={evaluation}
                  timelineT={timelineT}
                  showBasis={showBasis}
                  showSubspaces={showSubspaces}
                  overlayType={overlayType}
                  darkMode={darkMode}
                />
              )}

              {/* Contextual Inverse Undo Banner */}
              {applyInverse && evaluation?.undo && (
                evaluation.undo.is_invertible ? (
                  <div className="rounded-lg border border-emerald-200 dark:border-emerald-800 bg-emerald-50 dark:bg-emerald-950/40 px-3 py-2 text-xs text-emerald-800 dark:text-emerald-300">
                    Exact recovery verified: ‖M⁻¹(MD) − D‖∞ ={' '}
                    <span className="font-mono font-semibold">
                      {evaluation.undo.max_reconstruction_error?.toExponential(2)}
                    </span>
                    {evaluation.undo.shoes_and_socks_verified && activeSteps.length >= 2 && (
                      <> · Shoes-and-Socks (Aₖ⋯A₁)⁻¹ = A₁⁻¹⋯Aₖ⁻¹ verified</>
                    )}
                  </div>
                ) : (
                  <div className="rounded-lg border border-rose-200 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/40 px-3 py-2 text-xs text-rose-800 dark:text-rose-300">
                    Cannot invert singular matrix: {evaluation.inverse.reason}
                  </div>
                )
              )}
            </div>

            {/* Right Column: Active Pipeline Panel */}
            <div className="xl:col-span-4">
              <PipelinePanel
                dim={dim}
                steps={activeSteps}
                evaluation={evaluation}
                onMoveStep={handleMoveStep}
                onRemoveStep={handleRemoveStep}
                onSwapOrder={handleSwapOrder}
                onClearStack={handleReset}
                overlaySwapped={overlaySwapped}
                onToggleOverlaySwapped={setOverlaySwapped}
                timelineT={timelineT}
                onChangeTimelineT={(t) => {
                  setIsPlaying(false);
                  setTimelineT(t);
                }}
                isPlaying={isPlaying}
                onTogglePlay={handleTogglePlay}
              />
            </div>
          </div>

          {/* Bottom Zone: Full-Width 5-Tab Mathematical Inspector */}
          <MathInspector
            dim={dim}
            evaluation={evaluation}
            pivoting={pivoting}
            onChangePivoting={setPivoting}
            traceTarget={traceTarget}
            onChangeTraceTarget={setTraceTarget}
          />
        </div>
      </main>

      <ChallengesDrawer
        open={challengesOpen}
        onClose={() => setChallengesOpen(false)}
        challenges={challenges}
        dim={dim}
        steps={activeSteps}
        solvedIds={solvedIds}
        onMarkSolved={(id) =>
          setSolvedIds((prev) => {
            const next = new Set(prev);
            next.add(id);
            return next;
          })
        }
        onSwitchDim={(d) => setDim(d)}
      />
    </div>
  );
}
