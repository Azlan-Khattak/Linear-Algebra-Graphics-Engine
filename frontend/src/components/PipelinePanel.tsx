import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  GripVertical,
  Pause,
  Play,
  Trash2,
  X,
} from 'lucide-react';
import { useState } from 'react';
import type { Dimension, EvaluateResponse, TransformSpec } from '../types/linearAlgebra';
import { MathBlock } from './MathBlock';

interface PipelinePanelProps {
  dim: Dimension;
  steps: TransformSpec[];
  evaluation: EvaluateResponse | null;
  onMoveStep: (fromIdx: number, toIdx: number) => void;
  onRemoveStep: (idx: number) => void;
  onSwapOrder: () => void;
  onClearStack: () => void;
  overlaySwapped: boolean;
  onToggleOverlaySwapped: (v: boolean) => void;
  timelineT: number;
  onChangeTimelineT: (t: number) => void;
  isPlaying: boolean;
  onTogglePlay: () => void;
}

export function PipelinePanel({
  dim,
  steps,
  evaluation,
  onMoveStep,
  onRemoveStep,
  onSwapOrder,
  onClearStack,
  overlaySwapped,
  onToggleOverlaySwapped,
  timelineT,
  onChangeTimelineT,
  isPlaying,
  onTogglePlay,
}: PipelinePanelProps) {
  const [dragIdx, setDragIdx] = useState<number | null>(null);

  const diag = evaluation?.diagnostics;
  const maxT = Math.max(1, steps.length);

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm flex flex-col gap-3 h-full">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-bold text-slate-900 dark:text-white">Active Pipeline</h2>
        {steps.length > 0 && (
          <span className="text-[11px] font-mono text-slate-400">
            {steps.length} step{steps.length === 1 ? '' : 's'}
          </span>
        )}
      </div>

      {/* Step Cards */}
      {steps.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-800/40 p-4 text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
          Identity Matrix <strong className="text-slate-700 dark:text-slate-200">I</strong> active.
          Add a transformation from the left sidebar, drag a 2D basis arrow, or pick a Quick Demo above.
        </div>
      ) : (
        <div className="space-y-2 max-h-[260px] overflow-y-auto pr-0.5">
          {steps.map((step, idx) => (
            <div
              key={step.id}
              draggable
              onDragStart={() => setDragIdx(idx)}
              onDragOver={(e) => e.preventDefault()}
              onDrop={() => {
                if (dragIdx !== null && dragIdx !== idx) {
                  onMoveStep(dragIdx, idx);
                }
                setDragIdx(null);
              }}
              onDragEnd={() => setDragIdx(null)}
              className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 text-xs transition ${
                dragIdx === idx
                  ? 'border-blue-500 bg-blue-50/70 dark:bg-blue-950/40 opacity-80'
                  : 'border-slate-200 dark:border-slate-700 bg-slate-50/60 dark:bg-slate-800/60 hover:border-slate-300 dark:hover:border-slate-600'
              }`}
            >
              <GripVertical className="w-3.5 h-3.5 text-slate-400 cursor-grab shrink-0" />
              <div className="min-w-0 flex-1 truncate">
                <span className="font-mono font-bold text-blue-600 dark:text-blue-400 mr-1.5">
                  A{idx + 1}
                </span>
                <span className="text-slate-700 dark:text-slate-200 font-medium">
                  {step.label ?? step.type}
                </span>
              </div>
              <div className="flex items-center gap-0.5 shrink-0">
                <button
                  type="button"
                  disabled={idx === 0}
                  onClick={() => onMoveStep(idx, idx - 1)}
                  className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-600 dark:text-slate-300 disabled:opacity-30"
                  title="Move up (apply earlier)"
                >
                  <ArrowUp className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={idx === steps.length - 1}
                  onClick={() => onMoveStep(idx, idx + 1)}
                  className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-600 dark:text-slate-300 disabled:opacity-30"
                  title="Move down (apply later)"
                >
                  <ArrowDown className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onRemoveStep(idx)}
                  className="p-1 rounded hover:bg-rose-100 dark:hover:bg-rose-900/50 text-slate-500 hover:text-rose-600 dark:hover:text-rose-400"
                  title="Remove step"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Reorder / Commutativity Actions */}
      {steps.length >= 2 && (
        <div className="space-y-2">
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={onSwapOrder}
              className="inline-flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 hover:bg-slate-50 dark:hover:bg-slate-700 text-xs font-semibold text-slate-700 dark:text-slate-200 transition"
              title="Reverse pipeline order to demonstrate AB ≠ BA (Sec 2.1)"
            >
              <ArrowUpDown className="w-3.5 h-3.5 text-blue-600" />
              <span>Swap Order</span>
            </button>
            <button
              type="button"
              onClick={onClearStack}
              className="inline-flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 hover:bg-rose-50 dark:hover:bg-rose-950/40 text-xs font-semibold text-slate-600 dark:text-slate-300 hover:text-rose-600 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Clear</span>
            </button>
          </div>
          <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={overlaySwapped}
              onChange={(e) => onToggleOverlaySwapped(e.target.checked)}
              className="h-3.5 w-3.5 accent-orange-500 rounded"
            />
            <span>Overlay reversed order (AB vs BA)</span>
          </label>
        </div>
      )}

      {steps.length === 1 && (
        <button
          type="button"
          onClick={onClearStack}
          className="inline-flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-600 dark:text-slate-300 hover:bg-rose-50 hover:text-rose-600 transition"
        >
          <Trash2 className="w-3.5 h-3.5" />
          <span>Clear Stack</span>
        </button>
      )}

      {/* 60fps Timeline Scrubber & Play/Pause */}
      {steps.length > 0 && (
        <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50 p-2.5 space-y-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-slate-600 dark:text-slate-300">
              Animation Timeline
            </span>
            <span className="font-mono text-blue-600 dark:text-blue-400">
              t = {timelineT.toFixed(2)} / {steps.length}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onTogglePlay}
              className="p-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white shrink-0 transition"
              title={isPlaying ? 'Pause animation' : 'Play transformation sequence'}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            </button>
            <input
              type="range"
              min={0}
              max={maxT}
              step={0.01}
              value={Math.min(timelineT, maxT)}
              onChange={(e) => onChangeTimelineT(Number(e.target.value))}
              className="w-full accent-blue-600"
              aria-label="Timeline Scrubber"
            />
          </div>
        </div>
      )}

      {/* Composition Equation + 3 Core Metrics */}
      <div className="mt-auto pt-3 border-t border-slate-100 dark:border-slate-800 space-y-3">
        <div className="text-center text-sm">
          <MathBlock
            tex={evaluation?.M_equation_latex ?? `M = I_{${dim + 1}}`}
            display={true}
          />
        </div>

        <div className="grid grid-cols-3 gap-2 text-center">
          <div className="rounded-lg bg-slate-50 dark:bg-slate-800/70 border border-slate-200/70 dark:border-slate-700/70 p-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">Rank</div>
            <div className="text-base font-bold text-slate-900 dark:text-white">
              {diag ? `${diag.rank}/${dim}` : `${dim}/${dim}`}
            </div>
          </div>
          <div className="rounded-lg bg-slate-50 dark:bg-slate-800/70 border border-slate-200/70 dark:border-slate-700/70 p-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">Nullity</div>
            <div className="text-base font-bold text-slate-900 dark:text-white">
              {diag ? diag.nullity : 0}
            </div>
          </div>
          <div className="rounded-lg bg-slate-50 dark:bg-slate-800/70 border border-slate-200/70 dark:border-slate-700/70 p-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">Invertible</div>
            <div
              className={`text-base font-bold ${
                evaluation?.hom_is_invertible !== false
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : 'text-rose-600 dark:text-rose-400'
              }`}
            >
              {evaluation?.hom_is_invertible !== false ? 'Yes' : 'No'}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
