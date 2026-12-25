import {
  Activity,
  Award,
  Check,
  Download,
  Keyboard,
  Moon,
  Redo2,
  RotateCcw,
  Share2,
  Sun,
  Undo2,
  Wind,
} from 'lucide-react';
import { useState } from 'react';
import type { PresetInfo, WorkspaceMode } from '../types/linearAlgebra';

export type EngineStatus = 'waking' | 'live' | 'offline';

interface TopBarProps {
  mode: WorkspaceMode;
  onChangeMode: (mode: WorkspaceMode) => void;
  presets: PresetInfo[];
  onApplyPreset: (preset: PresetInfo) => void;
  onReset: () => void;
  onShareUrl: () => void;
  onOpenExport: () => void;
  onOpenShortcuts: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  reducedMotion: boolean;
  onToggleReducedMotion: () => void;
  darkMode: boolean;
  onToggleDark: () => void;
  onOpenChallenges: () => void;
  solvedCount: number;
  totalChallenges: number;
  activeHint: string;
  engineStatus: EngineStatus;
}

export function TopBar({
  mode,
  onChangeMode,
  presets,
  onApplyPreset,
  onReset,
  onShareUrl,
  onOpenExport,
  onOpenShortcuts,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  reducedMotion,
  onToggleReducedMotion,
  darkMode,
  onToggleDark,
  onOpenChallenges,
  solvedCount,
  totalChallenges,
  activeHint,
  engineStatus,
}: TopBarProps) {
  const [copied, setCopied] = useState(false);

  const handleShare = () => {
    onShareUrl();
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const statusPill =
    engineStatus === 'live'
      ? { label: 'Engine Live', cls: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800' }
      : engineStatus === 'waking'
        ? { label: 'Waking math engine…', cls: 'bg-amber-100 text-amber-800 dark:bg-amber-950/70 dark:text-amber-300 border-amber-200 dark:border-amber-800' }
        : { label: 'Offline Fallback', cls: 'bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300 border-slate-300 dark:border-slate-700' };

  return (
    <header className="border-b border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-slate-900/90 backdrop-blur sticky top-0 z-30">
      <div className="max-w-[1600px] mx-auto px-4 py-3 flex flex-col gap-2.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Brand + Engine Health Pill */}
          <div className="flex items-center gap-3 min-w-0">
            <div className="h-9 w-9 rounded-lg bg-blue-600 text-white font-bold flex items-center justify-center text-sm shadow-sm shrink-0">
              LA
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-900 dark:text-white truncate">
                  2D / 3D Linear Algebra Graphics Engine
                </h1>
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border ${statusPill.cls}`}
                >
                  <Activity className="w-2.5 h-2.5" />
                  {statusPill.label}
                </span>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 truncate">
                Lay, Lay &amp; McDonald (5th Ed.) Chapters 1–2 · From-Scratch FastAPI Engine
              </p>
            </div>
          </div>

          {/* Right Controls */}
          <div className="flex flex-wrap items-center gap-1.5">
            {/* 2D | 3D | Rectangular Segmented Toggle */}
            <div
              className="inline-flex rounded-lg bg-slate-100 dark:bg-slate-800 p-0.5 border border-slate-200 dark:border-slate-700"
              role="group"
              aria-label="Workspace Mode"
            >
              {(
                [
                  ['2d', '2D'],
                  ['3d', '3D'],
                  ['rectangular', 'Rectangular'],
                ] as Array<[WorkspaceMode, string]>
              ).map(([m, lbl]) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => onChangeMode(m)}
                  className={`px-2.5 py-1 text-xs font-semibold rounded-md transition ${
                    mode === m
                      ? 'bg-blue-600 text-white shadow-sm'
                      : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            {/* App-Level History Undo / Redo (distinct from Inverse M^-1) */}
            {mode !== 'rectangular' && (
              <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 overflow-hidden">
                <button
                  type="button"
                  disabled={!canUndo}
                  onClick={onUndo}
                  className="p-1.5 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-35 transition"
                  title="Undo workspace edit (Ctrl+Z)"
                  aria-label="Undo edit"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={!canRedo}
                  onClick={onRedo}
                  className="p-1.5 border-l border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-35 transition"
                  title="Redo workspace edit (Ctrl+Shift+Z)"
                  aria-label="Redo edit"
                >
                  <Redo2 className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {/* Challenges Drawer Button */}
            <button
              type="button"
              onClick={onOpenChallenges}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 hover:bg-amber-100 dark:hover:bg-amber-900/50 transition"
              title="Open Interactive Lay Ch. 1–2 Challenges"
            >
              <Award className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Challenges</span>
              <span className="px-1.5 py-0.2 rounded-full text-[10px] bg-amber-200/80 dark:bg-amber-800/80">
                {solvedCount}/{totalChallenges}
              </span>
            </button>

            {/* Export Studio */}
            {mode !== 'rectangular' && (
              <button
                type="button"
                onClick={onOpenExport}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 transition"
                title="Export PNG, Animated WebM, 2D SVG, or LaTeX Report"
              >
                <Download className="w-3.5 h-3.5 text-blue-600" />
                <span className="hidden sm:inline">Export</span>
              </button>
            )}

            {/* Share Link */}
            <button
              type="button"
              onClick={handleShare}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 transition"
              title="Copy shareable link encoding current workspace & pipeline"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" />
                  <span className="text-emerald-600 dark:text-emerald-400">Copied!</span>
                </>
              ) : (
                <>
                  <Share2 className="w-3.5 h-3.5" />
                  <span className="hidden md:inline">Share</span>
                </>
              )}
            </button>

            {/* Reduced Motion Toggle */}
            <button
              type="button"
              onClick={onToggleReducedMotion}
              className={`p-1.5 rounded-lg border transition ${
                reducedMotion
                  ? 'border-blue-400 bg-blue-50 dark:bg-blue-950/60 text-blue-600 dark:text-blue-400'
                  : 'border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700'
              }`}
              title={reducedMotion ? 'Reduced motion ON (click to enable animations)' : 'Toggle reduced motion'}
              aria-label="Toggle reduced motion"
            >
              <Wind className="w-4 h-4" />
            </button>

            {/* Keyboard Shortcuts */}
            <button
              type="button"
              onClick={onOpenShortcuts}
              className="p-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 transition"
              title="Keyboard shortcuts (?)"
              aria-label="Keyboard shortcuts"
            >
              <Keyboard className="w-4 h-4" />
            </button>

            {/* Dark/Light Toggle */}
            <button
              type="button"
              onClick={onToggleDark}
              className="p-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 transition"
              aria-label="Toggle color theme"
              title={darkMode ? 'Switch to light theme' : 'Switch to dark theme'}
            >
              {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Quick Demo Presets Bar */}
        {mode !== 'rectangular' && (
          <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-slate-100 dark:border-slate-800/80">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500 mr-1">
              Quick Demos
            </span>
            {presets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => onApplyPreset(preset)}
                title={`${preset.section}: ${preset.description}`}
                className="px-2.5 py-1 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/80 text-slate-700 dark:text-slate-200 hover:border-blue-400 hover:text-blue-600 dark:hover:text-blue-400 transition"
              >
                {preset.title}
                <span className="ml-1.5 text-[10px] text-slate-400">{preset.section}</span>
              </button>
            ))}
            <button
              type="button"
              onClick={onReset}
              className="ml-auto inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-rose-50 hover:text-rose-700 hover:border-rose-300 dark:hover:bg-rose-950/40 dark:hover:text-rose-300 transition"
              title="Clear transformation pipeline to Identity Matrix I"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset</span>
            </button>
          </div>
        )}

        {activeHint && (
          <div className="text-xs text-blue-700 dark:text-blue-300 bg-blue-50/80 dark:bg-blue-950/40 border border-blue-200/70 dark:border-blue-800/70 rounded-md px-3 py-1.5">
            {activeHint}
          </div>
        )}
      </div>
    </header>
  );
}
