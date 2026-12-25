import { AlertTriangle, CheckCircle2, ChevronUp, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiClient } from './api/client';
import { Canvas2D } from './components/Canvas2D';
import { ChallengesDrawer } from './components/ChallengesDrawer';
import { ControlSidebar } from './components/ControlSidebar';
import { ExportStudioModal } from './components/ExportStudioModal';
import { MathInspector } from './components/MathInspector';
import { PipelinePanel } from './components/PipelinePanel';
import { RectangularView } from './components/RectangularView';
import { ShortcutsModal } from './components/ShortcutsModal';
import { TopBar, type EngineStatus } from './components/TopBar';
import { Viewport3D } from './components/Viewport3D';
import { HighlightProvider } from './context/HighlightContext';
import {
  STATIC_EVALUATION_SNAPSHOTS,
  STATIC_PRESETS,
  STATIC_SHAPES_2D,
  STATIC_SHAPES_3D,
} from './data/presetSnapshots';
import type {
  ChallengeInfo,
  Dimension,
  EvaluateResponse,
  IterateResponse,
  NonlinearCompareResponse,
  NonlinearMapType,
  PivotingMode,
  PresetInfo,
  ShapePayload,
  SolveResponse,
  TraceTarget,
  TransformSpec,
  WorkspaceMode,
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

interface ToastItem {
  id: string;
  message: string;
  tone: 'info' | 'error';
}

interface HistorySnapshot {
  steps2d: TransformSpec[];
  steps3d: TransformSpec[];
  shapeName2d: string;
  shapeName3d: string;
}

export default function App() {
  const initialUrl = useRef(decodeStateFromUrl());

  const [mode, setMode] = useState<WorkspaceMode>(
    initialUrl.current?.dim === 3 ? '3d' : '2d',
  );
  const dim: Dimension = mode === '3d' ? 3 : 2;

  const [darkMode, setDarkMode] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(() =>
    typeof window !== 'undefined'
      ? window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
      : false,
  );
  const [engineStatus, setEngineStatus] = useState<EngineStatus>('waking');

  // Catalogs initialized with static fallbacks for instant cold-start UX
  const [shapes2d, setShapes2d] = useState<ShapePayload[]>(STATIC_SHAPES_2D);
  const [shapes3d, setShapes3d] = useState<ShapePayload[]>(STATIC_SHAPES_3D);
  const [presets, setPresets] = useState<PresetInfo[]>(STATIC_PRESETS);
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

  // App-level Undo / Redo history stack
  const [past, setPast] = useState<HistorySnapshot[]>([]);
  const [future, setFuture] = useState<HistorySnapshot[]>([]);

  // Display, Pedagogy & Math Controls
  const [applyInverse, setApplyInverse] = useState(initialUrl.current?.applyInverse ?? false);
  const [showBasis, setShowBasis] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const [showSubspaces, setShowSubspaces] = useState(false);
  const [showLinComb, setShowLinComb] = useState(false);
  const [pivotPinEnabled, setPivotPinEnabled] = useState(false);
  const [pivotPoint, setPivotPoint] = useState<[number, number]>([2, 1]);
  const [iterateEnabled, setIterateEnabled] = useState(false);
  const [iterateK, setIterateK] = useState(8);
  const [iterateData, setIterateData] = useState<IterateResponse | null>(null);
  const [nonlinearMap, setNonlinearMap] = useState<NonlinearMapType | 'off'>('off');
  const [nonlinearData, setNonlinearData] = useState<NonlinearCompareResponse | null>(null);
  const [solutionSet3D, setSolutionSet3D] = useState<SolveResponse | null>(null);

  const [showPerspective, setShowPerspective] = useState(
    initialUrl.current?.showPerspective ?? false,
  );
  const [cameraD, setCameraD] = useState(initialUrl.current?.cameraD ?? 8.0);
  const [debouncedCameraD, setDebouncedCameraD] = useState(initialUrl.current?.cameraD ?? 8.0);
  const [overlaySwapped, setOverlaySwapped] = useState(initialUrl.current?.overlaySwapped ?? false);
  const [pivoting, setPivoting] = useState<PivotingMode>('partial');
  const [traceTarget, setTraceTarget] = useState<TraceTarget>('inverse_M');
  const [exactRational, setExactRational] = useState(false);
  const [activeHint, setActiveHint] = useState('');

  // Evaluation payload (initialized with instant static snapshot)
  const [evaluation, setEvaluation] = useState<EvaluateResponse | null>(
    STATIC_EVALUATION_SNAPSHOTS.inverse_undo,
  );

  // Modals, Drawers & Toasts
  const [challengesOpen, setChallengesOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false);
  const [solvedIds, setSolvedIds] = useState<Set<string>>(() => new Set());
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [resetViewTrigger, setResetViewTrigger] = useState(0);

  // Active canvas ref for Export Studio PNG/WebM
  const activeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const handleRegisterCanvas = useCallback((el: HTMLCanvasElement | null) => {
    activeCanvasRef.current = el;
  }, []);

  const notify = useCallback((message: string, tone: 'info' | 'error' = 'info') => {
    const id = uid();
    setToasts((prev) => [...prev.slice(-3), { id, message, tone }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  const activeSteps = dim === 2 ? steps2d : steps3d;
  const setActiveSteps = dim === 2 ? setSteps2d : setSteps3d;
  const activeShapeName = dim === 2 ? shapeName2d : shapeName3d;
  const activeCustomShape = dim === 2 ? customShape2d : customShape3d;

  // Only non-muted steps are sent to FastAPI & rendered on canvas
  const unmutedSteps = useMemo(() => activeSteps.filter((s) => !s.muted), [activeSteps]);

  const [timelineT, setTimelineT] = useState(unmutedSteps.length);
  const [isPlaying, setIsPlaying] = useState(false);

  // Snapshot current state into Undo history before mutating pipeline/shape
  const pushHistory = useCallback(() => {
    setPast((prev) => [
      ...prev.slice(-29),
      { steps2d, steps3d, shapeName2d, shapeName3d },
    ]);
    setFuture([]);
  }, [steps2d, steps3d, shapeName2d, shapeName3d]);

  const handleUndoEdit = useCallback(() => {
    setPast((prev) => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      setFuture((f) => [{ steps2d, steps3d, shapeName2d, shapeName3d }, ...f]);
      setSteps2d(last.steps2d);
      setSteps3d(last.steps3d);
      setShapeName2d(last.shapeName2d);
      setShapeName3d(last.shapeName3d);
      return prev.slice(0, -1);
    });
  }, [steps2d, steps3d, shapeName2d, shapeName3d]);

  const handleRedoEdit = useCallback(() => {
    setFuture((prev) => {
      if (prev.length === 0) return prev;
      const [next, ...rest] = prev;
      setPast((p) => [...p, { steps2d, steps3d, shapeName2d, shapeName3d }]);
      setSteps2d(next.steps2d);
      setSteps3d(next.steps3d);
      setShapeName2d(next.shapeName2d);
      setShapeName3d(next.shapeName3d);
      return rest;
    });
  }, [steps2d, steps3d, shapeName2d, shapeName3d]);

  // Sync dark mode class
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  // Clamp timelineT when active step count changes
  useEffect(() => {
    setTimelineT(unmutedSteps.length);
    setIsPlaying(false);
  }, [unmutedSteps.length, dim]);

  // 60fps requestAnimationFrame timeline playback (honors reducedMotion)
  useEffect(() => {
    if (!isPlaying || unmutedSteps.length === 0) return;
    if (reducedMotion) {
      setTimelineT(unmutedSteps.length);
      setIsPlaying(false);
      return;
    }
    let rafId = 0;
    let lastTime = performance.now();
    const maxT = unmutedSteps.length;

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
  }, [isPlaying, unmutedSteps.length, reducedMotion]);

  // Background health ping + initial catalog hydration (cold-start resilient)
  useEffect(() => {
    const controller = new AbortController();
    void apiClient
      .health(controller.signal)
      .then(() => {
        setEngineStatus('live');
        return Promise.all([
          apiClient.getShapes(2),
          apiClient.getShapes(3),
          apiClient.getPresets(),
          apiClient.getChallenges(),
        ]);
      })
      .then(([s2, s3, pr, ch]) => {
        setShapes2d(s2);
        setShapes3d(s3);
        setPresets(pr);
        setChallenges(ch);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setEngineStatus('offline');
        }
      });
    return () => controller.abort();
  }, []);

  // Debounce cameraD slider
  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedCameraD(cameraD), 100);
    return () => window.clearTimeout(timer);
  }, [cameraD]);

  // Evaluate pipeline via FastAPI
  useEffect(() => {
    if (mode === 'rectangular') return;
    const controller = new AbortController();
    void apiClient
      .evaluate(
        {
          dim,
          shape_name: activeCustomShape ? undefined : activeShapeName,
          custom_shape: activeCustomShape,
          steps: unmutedSteps.map(({ type, label, params }) => ({ type, label, params })),
          apply_inverse: applyInverse,
          show_perspective: dim === 3 && showPerspective,
          camera_d: debouncedCameraD,
          pivoting,
          trace_target: traceTarget,
          exact_rational: exactRational,
        },
        controller.signal,
      )
      .then((res) => {
        if (!controller.signal.aborted) {
          setEvaluation(res);
          setEngineStatus('live');
        }
      })
      .catch((err) => {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
          return;
        }
        notify(err instanceof Error ? err.message : 'Backend evaluation error.', 'error');
      });

    return () => controller.abort();
  }, [
    mode,
    dim,
    activeShapeName,
    activeCustomShape,
    unmutedSteps,
    applyInverse,
    showPerspective,
    debouncedCameraD,
    pivoting,
    traceTarget,
    exactRational,
    notify,
  ]);

  // Fetch Matrix Powers Iteration Trail (M^k) when toggled on
  useEffect(() => {
    if (!iterateEnabled || mode === 'rectangular') {
      setIterateData(null);
      return;
    }
    const controller = new AbortController();
    void apiClient
      .iteratePowers(
        {
          dim,
          shape_name: activeCustomShape ? undefined : activeShapeName,
          custom_shape: activeCustomShape,
          steps: unmutedSteps.map(({ type, label, params }) => ({ type, label, params })),
          k: iterateK,
          compute_equilibrium: true,
        },
        controller.signal,
      )
      .then((res) => {
        if (!controller.signal.aborted) setIterateData(res);
      })
      .catch((err) => {
        if (!controller.signal.aborted && !(err instanceof DOMException && err.name === 'AbortError')) {
          notify(err instanceof Error ? err.message : 'Iteration request failed.', 'error');
        }
      });
    return () => controller.abort();
  }, [iterateEnabled, iterateK, mode, dim, activeShapeName, activeCustomShape, unmutedSteps, notify]);

  // Fetch Non-Linear Comparison Overlay (Sec 1.8) when selected
  useEffect(() => {
    if (nonlinearMap === 'off' || mode !== '2d') {
      setNonlinearData(null);
      return;
    }
    const controller = new AbortController();
    void apiClient
      .nonlinearCompare(
        nonlinearMap,
        evaluation?.blocks.A,
        evaluation?.blocks.b,
        controller.signal,
      )
      .then((res) => {
        if (!controller.signal.aborted) setNonlinearData(res);
      })
      .catch((err) => {
        if (!controller.signal.aborted && !(err instanceof DOMException && err.name === 'AbortError')) {
          notify(err instanceof Error ? err.message : 'Non-linear comparison failed.', 'error');
        }
      });
    return () => controller.abort();
  }, [nonlinearMap, mode, evaluation?.blocks.A, evaluation?.blocks.b, notify]);

  const handleTogglePlay = useCallback(() => {
    if (isPlaying) {
      setIsPlaying(false);
    } else {
      if (timelineT >= unmutedSteps.length - 0.01) {
        setTimelineT(0);
      }
      setIsPlaying(true);
    }
  }, [isPlaying, timelineT, unmutedSteps.length]);

  // Global keyboard shortcuts (ignored when typing inside inputs/textareas/selects)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || target?.isContentEditable) {
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedoEdit();
        else handleUndoEdit();
        return;
      }

      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
        return;
      }

      if (e.key === 'Escape') {
        setShortcutsOpen(false);
        setExportOpen(false);
        return;
      }

      if (mode === 'rectangular') return;

      if (e.code === 'Space') {
        e.preventDefault();
        handleTogglePlay();
      } else if (e.key.toLowerCase() === 'r') {
        setResetViewTrigger((c) => c + 1);
      } else if (e.key.toLowerCase() === 'g' && dim === 2) {
        setShowGrid((v) => !v);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mode, dim, handleTogglePlay, handleUndoEdit, handleRedoEdit]);

  const handleApplyPreset = (preset: PresetInfo) => {
    pushHistory();
    const newSteps: TransformSpec[] = preset.steps.map((s) => ({
      id: uid(),
      type: s.type,
      label: s.label,
      params: s.params,
    }));
    setMode(preset.dim === 3 ? '3d' : '2d');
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
    setIterateEnabled(false);
    setNonlinearMap('off');
    if (engineStatus !== 'live' && STATIC_EVALUATION_SNAPSHOTS[preset.id]) {
      setEvaluation(STATIC_EVALUATION_SNAPSHOTS[preset.id]);
    }
    setActiveHint(`${preset.title} (${preset.section}): ${preset.description}`);
  };

  const handleReset = () => {
    pushHistory();
    setActiveSteps([]);
    setApplyInverse(false);
    setShowPerspective(false);
    setShowSubspaces(false);
    setOverlaySwapped(false);
    setIterateEnabled(false);
    setNonlinearMap('off');
    setSolutionSet3D(null);
    setActiveHint('');
  };

  const handleAddStep = (spec: Omit<TransformSpec, 'id'>) => {
    pushHistory();
    setActiveSteps((prev) => [...prev, { ...spec, id: uid() }]);
    setActiveHint('');
  };

  const handleAddStepGroup = (
    groupSteps: Array<Omit<TransformSpec, 'id'>>,
    groupLabel: string,
  ) => {
    pushHistory();
    const gid = uid();
    const wrapped: TransformSpec[] = groupSteps.map((s) => ({
      ...s,
      id: uid(),
      groupId: gid,
      groupLabel,
    }));
    setActiveSteps((prev) => [...prev, ...wrapped]);
    setTimelineT(0);
    if (!reducedMotion) setIsPlaying(true);
    notify(`Added grouped block: ${groupLabel}`, 'info');
  };

  const handleLoadElementarySteps = (
    rawSteps: Array<{ type: string; label?: string; params: Record<string, unknown> }>,
    groupLabel: string,
  ) => {
    pushHistory();
    const gid = uid();
    const wrapped: TransformSpec[] = rawSteps.map((s) => ({
      ...s,
      id: uid(),
      groupId: gid,
      groupLabel,
    }));
    setActiveSteps(wrapped);
    setTimelineT(0);
    if (!reducedMotion) setIsPlaying(true);
    setActiveHint(
      'Elementary Matrix Decomposition (Sec 2.2): Watch A = E₁⁻¹E₂⁻¹⋯Eₖ⁻¹ unfold step-by-step as pure shears, scalings, and swaps!',
    );
  };

  const handleLoadMigrationPreset = () => {
    pushHistory();
    setMode('2d');
    setCustomShape2d(null);
    setShapeName2d('Asymmetric House');
    setSteps2d([
      {
        id: uid(),
        type: 'custom',
        label: 'Migration M [[0.95, 0.03], [0.05, 0.97]]',
        params: { a11: 0.95, a12: 0.03, a21: 0.05, a22: 0.97, tx: 0, ty: 0 },
      },
    ]);
    setIterateEnabled(true);
    setIterateK(15);
    setNonlinearMap('off');
    setActiveHint(
      'Sec 1.10 Population Migration: Iterating M¹…M¹⁵ converges toward the equilibrium ray Nul(M − I) = Span{[0.375, 0.625]ᵀ}.',
    );
  };

  const handleMoveStep = (fromIdx: number, toIdx: number) => {
    pushHistory();
    setActiveSteps((prev) => {
      if (toIdx < 0 || toIdx >= prev.length) return prev;
      const copy = [...prev];
      const [moved] = copy.splice(fromIdx, 1);
      copy.splice(toIdx, 0, moved);
      return copy;
    });
  };

  const handleRemoveStep = (idx: number) => {
    pushHistory();
    setActiveSteps((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleToggleMuteStep = (idx: number) => {
    pushHistory();
    setActiveSteps((prev) =>
      prev.map((s, i) => (i === idx ? { ...s, muted: !s.muted } : s)),
    );
  };

  const handleUpdateStepParams = (
    idx: number,
    params: Record<string, unknown>,
    label?: string,
  ) => {
    setActiveSteps((prev) =>
      prev.map((s, i) => (i === idx ? { ...s, params, label: label ?? s.label } : s)),
    );
  };

  const handleSwapOrder = () => {
    pushHistory();
    setActiveSteps((prev) => [...prev].reverse());
  };

  const handleCommitBasisDrag = useCallback(
    (e1: [number, number], e2: [number, number], b: [number, number]) => {
      pushHistory();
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
    [pushHistory],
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

  const overlayType: 'none' | 'inverse' | 'reversed' =
    applyInverse && evaluation?.undo?.is_invertible
      ? 'inverse'
      : overlaySwapped && evaluation?.D_reversed && !(dim === 3 && showPerspective)
        ? 'reversed'
        : 'none';

  return (
    <HighlightProvider>
      <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
        <TopBar
          mode={mode}
          onChangeMode={(m) => {
            setMode(m);
            setActiveHint('');
          }}
          presets={presets}
          onApplyPreset={handleApplyPreset}
          onReset={handleReset}
          onShareUrl={handleShareUrl}
          onOpenExport={() => setExportOpen(true)}
          onOpenShortcuts={() => setShortcutsOpen(true)}
          canUndo={past.length > 0}
          canRedo={future.length > 0}
          onUndo={handleUndoEdit}
          onRedo={handleRedoEdit}
          reducedMotion={reducedMotion}
          onToggleReducedMotion={() => setReducedMotion((v) => !v)}
          darkMode={darkMode}
          onToggleDark={() => setDarkMode((v) => !v)}
          onOpenChallenges={() => setChallengesOpen(true)}
          solvedCount={solvedIds.size}
          totalChallenges={challenges.length || 5}
          activeHint={activeHint}
          engineStatus={engineStatus}
        />

        {/* Dismissible Toast Stack */}
        {toasts.length > 0 && (
          <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm">
            {toasts.map((t) => (
              <div
                key={t.id}
                className={`rounded-lg border px-3.5 py-2.5 text-xs shadow-lg flex items-center justify-between gap-2 ${
                  t.tone === 'error'
                    ? 'border-rose-300 dark:border-rose-800 bg-rose-50 dark:bg-rose-950 text-rose-800 dark:text-rose-200'
                    : 'border-blue-200 dark:border-blue-800 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-100'
                }`}
              >
                <span>{t.message}</span>
                <button
                  type="button"
                  onClick={() => setToasts((prev) => prev.filter((x) => x.id !== t.id))}
                  className="p-0.5 rounded hover:bg-black/10"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}

        <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 py-4">
          {mode === 'rectangular' ? (
            <RectangularView
              darkMode={darkMode}
              onError={(msg) => notify(msg, 'error')}
            />
          ) : (
            <div className="flex flex-col lg:flex-row gap-4">
              {/* Left Sidebar */}
              <ControlSidebar
                dim={dim}
                shapes={dim === 2 ? shapes2d : shapes3d}
                selectedShapeName={activeShapeName}
                customShape={activeCustomShape}
                onSelectBuiltinShape={(name) => {
                  pushHistory();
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
                onAddStepGroup={handleAddStepGroup}
                applyInverse={applyInverse}
                onToggleInverse={setApplyInverse}
                showBasis={showBasis}
                onToggleBasis={setShowBasis}
                showGrid={showGrid}
                onToggleGrid={setShowGrid}
                showSubspaces={showSubspaces}
                onToggleSubspaces={setShowSubspaces}
                showLinComb={showLinComb}
                onToggleLinComb={setShowLinComb}
                pivotPinEnabled={pivotPinEnabled}
                onTogglePivotPin={setPivotPinEnabled}
                pivotPoint={pivotPoint}
                onChangePivotPoint={setPivotPoint}
                iterateEnabled={iterateEnabled}
                onToggleIterate={setIterateEnabled}
                iterateK={iterateK}
                onChangeIterateK={setIterateK}
                onLoadMigrationPreset={handleLoadMigrationPreset}
                nonlinearMap={nonlinearMap}
                onChangeNonlinearMap={setNonlinearMap}
                showPerspective={showPerspective}
                onTogglePerspective={setShowPerspective}
                cameraD={cameraD}
                onChangeCameraD={setCameraD}
                activeShapeVertices={evaluation?.D_original}
              />

              {/* Main Workspace */}
              <div className="flex-1 min-w-0 flex flex-col gap-4">
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                  <div className="xl:col-span-8 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm flex flex-col gap-3">
                    {/* Status Badge Strip */}
                    <div className="flex flex-wrap items-center gap-2">
                      {evaluation?.hom_is_invertible !== false ? (
                        <span
                          data-testid="status-badge"
                          className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-100 dark:bg-emerald-950/70 text-emerald-800 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          Invertible · Full Rank ({evaluation?.diagnostics.rank ?? dim}/{dim})
                        </span>
                      ) : (
                        <span
                          data-testid="status-badge"
                          className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-rose-100 dark:bg-rose-950/70 text-rose-800 dark:text-rose-300 border border-rose-200 dark:border-rose-800"
                        >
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
                      {iterateEnabled && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-100 dark:bg-indigo-950/70 text-indigo-800 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800">
                          M¹…M^{iterateK} Trail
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
                        showLinComb={showLinComb}
                        pivotPinEnabled={pivotPinEnabled}
                        pivotPoint={pivotPoint}
                        onChangePivotPoint={setPivotPoint}
                        iterateData={iterateData}
                        nonlinearData={nonlinearData}
                        overlayType={overlayType}
                        darkMode={darkMode}
                        resetViewTrigger={resetViewTrigger}
                        onCommitBasisDrag={handleCommitBasisDrag}
                        onRegisterCanvas={handleRegisterCanvas}
                      />
                    ) : (
                      <Viewport3D
                        evaluation={evaluation}
                        timelineT={timelineT}
                        showBasis={showBasis}
                        showSubspaces={showSubspaces}
                        solutionSet3D={solutionSet3D}
                        iterateData={iterateData}
                        overlayType={overlayType}
                        darkMode={darkMode}
                        resetViewTrigger={resetViewTrigger}
                        onRegisterCanvas={handleRegisterCanvas}
                      />
                    )}

                    {/* Equilibrium readout when Iterate M^k finds Nul(M - I) */}
                    {iterateEnabled && iterateData?.equilibrium?.normalized_steady_state && (
                      <div className="rounded-lg border border-emerald-200 dark:border-emerald-800 bg-emerald-50 dark:bg-emerald-950/40 px-3 py-2 text-xs text-emerald-800 dark:text-emerald-300">
                        <strong>Sec 1.10 Equilibrium via Nul(M − I):</strong> Steady-state ={' '}
                        <code className="font-mono font-bold">
                          [{iterateData.equilibrium.normalized_steady_state.map((v) => v.toFixed(4)).join(', ')}]ᵀ
                        </code>{' '}
                        ({iterateData.equilibrium.explanation})
                      </div>
                    )}

                    {/* Contextual Inverse Undo Banner */}
                    {applyInverse && evaluation?.undo && (
                      evaluation.undo.is_invertible ? (
                        <div className="rounded-lg border border-emerald-200 dark:border-emerald-800 bg-emerald-50 dark:bg-emerald-950/40 px-3 py-2 text-xs text-emerald-800 dark:text-emerald-300">
                          Exact recovery verified: ‖M⁻¹(MD) − D‖∞ ={' '}
                          <span className="font-mono font-semibold">
                            {evaluation.undo.max_reconstruction_error?.toExponential(2)}
                          </span>
                          {evaluation.undo.shoes_and_socks_verified && unmutedSteps.length >= 2 && (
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
                      onToggleMuteStep={handleToggleMuteStep}
                      onUpdateStepParams={handleUpdateStepParams}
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

                {/* Desktop Full-Width 6-Tab Math Inspector (>= 1024px) */}
                <div className="hidden lg:block">
                  <MathInspector
                    dim={dim}
                    evaluation={evaluation}
                    pivoting={pivoting}
                    onChangePivoting={setPivoting}
                    traceTarget={traceTarget}
                    onChangeTraceTarget={setTraceTarget}
                    exactRational={exactRational}
                    onToggleExactRational={setExactRational}
                    onLoadElementarySteps={handleLoadElementarySteps}
                    onSolutionSetChange={setSolutionSet3D}
                    onNotify={notify}
                  />
                </div>

                {/* Mobile/Tablet Collapsible Bottom Drawer for MathInspector (< 1024px) */}
                <div className="lg:hidden">
                  <button
                    type="button"
                    onClick={() => setMobileInspectorOpen((v) => !v)}
                    className="w-full flex items-center justify-between px-4 py-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-xs font-bold shadow-sm"
                  >
                    <span>
                      {mobileInspectorOpen ? 'Hide Mathematical Inspector' : 'Open Mathematical Inspector (6 Tabs)'}
                    </span>
                    <ChevronUp
                      className={`w-4 h-4 transition-transform ${
                        mobileInspectorOpen ? 'rotate-180' : ''
                      }`}
                    />
                  </button>
                  {mobileInspectorOpen && (
                    <div className="mt-2">
                      <MathInspector
                        dim={dim}
                        evaluation={evaluation}
                        pivoting={pivoting}
                        onChangePivoting={setPivoting}
                        traceTarget={traceTarget}
                        onChangeTraceTarget={setTraceTarget}
                        exactRational={exactRational}
                        onToggleExactRational={setExactRational}
                        onLoadElementarySteps={handleLoadElementarySteps}
                        onSolutionSetChange={setSolutionSet3D}
                        onNotify={notify}
                      />
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </main>

        <ChallengesDrawer
          open={challengesOpen}
          onClose={() => setChallengesOpen(false)}
          challenges={challenges}
          dim={dim}
          steps={unmutedSteps}
          solvedIds={solvedIds}
          onMarkSolved={(id) =>
            setSolvedIds((prev) => {
              const next = new Set(prev);
              next.add(id);
              return next;
            })
          }
          onSwitchDim={(d) => setMode(d === 3 ? '3d' : '2d')}
        />

        <ExportStudioModal
          open={exportOpen}
          onClose={() => setExportOpen(false)}
          dim={dim}
          evaluation={evaluation}
          getActiveCanvas={() => activeCanvasRef.current}
          onStartPlaybackForRecording={() => {
            setTimelineT(0);
            setIsPlaying(true);
          }}
          onNotify={notify}
        />

        <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
      </div>
    </HighlightProvider>
  );
}
