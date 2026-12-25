import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ChevronDown,
  ChevronRight,
  Eye,
  EyeOff,
  FolderOpen,
  GripVertical,
  Pause,
  Play,
  SlidersHorizontal,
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
  onToggleMuteStep: (idx: number) => void;
  onUpdateStepParams: (idx: number, params: Record<string, unknown>, label?: string) => void;
  onSwapOrder: () => void;
  onClearStack: () => void;
  overlaySwapped: boolean;
  onToggleOverlaySwapped: (v: boolean) => void;
  timelineT: number;
  onChangeTimelineT: (t: number) => void;
  isPlaying: boolean;
  onTogglePlay: () => void;
}

function buildUpdatedLabel(step: TransformSpec, params: Record<string, unknown>): string {
  if (step.type === 'rotate') return `Rotate ${params.angle}°`;
  if (step.type === 'rotate_x') return `Rotate X ${params.angle}°`;
  if (step.type === 'rotate_y') return `Rotate Y ${params.angle}°`;
  if (step.type === 'rotate_z') return `Rotate Z ${params.angle}°`;
  if (step.type === 'translate') {
    return 'tz' in params
      ? `Translate (${params.tx}, ${params.ty}, ${params.tz})`
      : `Translate (${params.tx}, ${params.ty})`;
  }
  if (step.type === 'scale') {
    return 'sz' in params
      ? `Scale (${params.sx}, ${params.sy}, ${params.sz})`
      : `Scale (${params.sx}, ${params.sy})`;
  }
  if (step.type === 'shear') {
    return 'kx' in params
      ? `Shear (${params.kx}, ${params.ky})`
      : `Shear (xy=${params.xy ?? 0}, xz=${params.xz ?? 0})`;
  }
  return step.label ?? step.type;
}

export function PipelinePanel({
  dim,
  steps,
  evaluation,
  onMoveStep,
  onRemoveStep,
  onToggleMuteStep,
  onUpdateStepParams,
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
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [collapsedGroups, setCollapsedGroups] = useState<Set<string>>(() => new Set());

  const activeStepsCount = steps.filter((s) => !s.muted).length;
  const diag = evaluation?.diagnostics;
  const maxT = Math.max(1, activeStepsCount);

  const toggleGroup = (gid: string) => {
    setCollapsedGroups((prev) => {
      const next = new Set(prev);
      if (next.has(gid)) next.delete(gid);
      else next.add(gid);
      return next;
    });
  };

  // Group consecutive steps sharing the same groupId
  const renderItems: Array<
    | { kind: 'single'; step: TransformSpec; idx: number }
    | { kind: 'group'; groupId: string; groupLabel: string; entries: Array<{ step: TransformSpec; idx: number }> }
  > = [];

  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    if (st.groupId) {
      const last = renderItems[renderItems.length - 1];
      if (last && last.kind === 'group' && last.groupId === st.groupId) {
        last.entries.push({ step: st, idx: i });
      } else {
        renderItems.push({
          kind: 'group',
          groupId: st.groupId,
          groupLabel: st.groupLabel ?? 'Step Group',
          entries: [{ step: st, idx: i }],
        });
      }
    } else {
      renderItems.push({ kind: 'single', step: st, idx: i });
    }
  }

  const renderInlineEditor = (step: TransformSpec, idx: number) => {
    const p = step.params;
    const setParam = (key: string, val: number) => {
      const next = { ...p, [key]: val };
      onUpdateStepParams(idx, next, buildUpdatedLabel(step, next));
    };

    if (step.type === 'rotate' || step.type === 'rotate_x' || step.type === 'rotate_y' || step.type === 'rotate_z') {
      const ang = Number(p.angle ?? 0);
      return (
        <div className="pt-2 mt-2 border-t border-slate-200 dark:border-slate-700 space-y-1">
          <div className="flex justify-between text-[11px]">
            <span className="text-slate-500">Angle θ</span>
            <span className="font-mono font-semibold">{ang}°</span>
          </div>
          <input
            type="range"
            min={-180}
            max={180}
            step={5}
            value={ang}
            onChange={(e) => setParam('angle', Number(e.target.value))}
            className="w-full accent-blue-600"
          />
        </div>
      );
    }

    const numericKeys = Object.keys(p).filter((k) => typeof p[k] === 'number');
    if (numericKeys.length > 0) {
      return (
        <div className="pt-2 mt-2 border-t border-slate-200 dark:border-slate-700 grid grid-cols-2 gap-1.5">
          {numericKeys.map((k) => (
            <label key={k} className="text-[11px] space-y-0.5">
              <span className="text-slate-500">{k}</span>
              <input
                type="number"
                step={k === 'angle' ? 5 : 0.25}
                value={Number(p[k])}
                onChange={(e) => {
                  const num = Number(e.target.value);
                  if (!Number.isNaN(num)) setParam(k, num);
                }}
                className="w-full rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-1.5 py-0.5 text-[11px] font-mono"
              />
            </label>
          ))}
        </div>
      );
    }

    return (
      <div className="pt-2 mt-2 border-t border-slate-200 dark:border-slate-700 text-[11px] text-slate-400">
        Fixed preset step (use Mute/Order controls).
      </div>
    );
  };

  const renderStepCard = (step: TransformSpec, idx: number, activeOrderNum: number | null) => {
    const isExpanded = expandedId === step.id;
    return (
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
        className={`rounded-lg border px-2.5 py-2 text-xs transition ${
          step.muted
            ? 'border-dashed border-slate-300 dark:border-slate-700 bg-slate-100/60 dark:bg-slate-900/40 opacity-55'
            : dragIdx === idx
              ? 'border-blue-500 bg-blue-50/70 dark:bg-blue-950/40 opacity-80'
              : 'border-slate-200 dark:border-slate-700 bg-slate-50/60 dark:bg-slate-800/60 hover:border-slate-300 dark:hover:border-slate-600'
        }`}
      >
        <div className="flex items-center gap-1.5">
          <GripVertical className="w-3.5 h-3.5 text-slate-400 cursor-grab shrink-0" />
          <button
            type="button"
            onClick={() => setExpandedId(isExpanded ? null : step.id)}
            className="min-w-0 flex-1 text-left truncate flex items-center gap-1"
            title="Click to edit parameters inline"
          >
            <span className="font-mono font-bold text-blue-600 dark:text-blue-400">
              {activeOrderNum !== null ? `A${activeOrderNum}` : '—'}
            </span>
            <span
              className={`truncate font-medium ${
                step.muted ? 'line-through text-slate-400' : 'text-slate-700 dark:text-slate-200'
              }`}
            >
              {step.label ?? step.type}
            </span>
          </button>
          <div className="flex items-center gap-0.5 shrink-0">
            <button
              type="button"
              onClick={() => setExpandedId(isExpanded ? null : step.id)}
              className={`p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-700 ${
                isExpanded ? 'text-blue-600' : 'text-slate-400'
              }`}
              title="Edit parameters inline"
            >
              <SlidersHorizontal className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => onToggleMuteStep(idx)}
              className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-500 dark:text-slate-300"
              title={step.muted ? 'Unmute (re-enable step)' : 'Mute / bypass step without deleting'}
            >
              {step.muted ? <EyeOff className="w-3.5 h-3.5 text-amber-500" /> : <Eye className="w-3.5 h-3.5" />}
            </button>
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
        {isExpanded && renderInlineEditor(step, idx)}
      </div>
    );
  };

  // Precompute active index numbering (skipping muted steps)
  const activeNums: Array<number | null> = [];
  let running = 0;
  for (const st of steps) {
    if (st.muted) {
      activeNums.push(null);
    } else {
      running += 1;
      activeNums.push(running);
    }
  }

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm flex flex-col gap-3 h-full">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-bold text-slate-900 dark:text-white">Active Pipeline</h2>
        {steps.length > 0 && (
          <span className="text-[11px] font-mono text-slate-400">
            {activeStepsCount}/{steps.length} active
          </span>
        )}
      </div>

      {/* Step Cards & Collapsible Step Groups */}
      {steps.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-800/40 p-4 text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
          Identity Matrix <strong className="text-slate-700 dark:text-slate-200">I</strong> active.
          Add a transformation from the left sidebar, drag a 2D basis arrow, or pick a Quick Demo above.
        </div>
      ) : (
        <div className="space-y-2 max-h-[290px] overflow-y-auto pr-0.5">
          {renderItems.map((item) => {
            if (item.kind === 'single') {
              return renderStepCard(item.step, item.idx, activeNums[item.idx]);
            }
            const isCollapsed = collapsedGroups.has(item.groupId);
            return (
              <div
                key={item.groupId}
                className="rounded-lg border border-indigo-200 dark:border-indigo-800/80 bg-indigo-50/40 dark:bg-indigo-950/20 p-1.5 space-y-1.5"
              >
                <button
                  type="button"
                  onClick={() => toggleGroup(item.groupId)}
                  className="w-full flex items-center justify-between px-1.5 py-0.5 text-[11px] font-semibold text-indigo-800 dark:text-indigo-300"
                >
                  <span className="inline-flex items-center gap-1.5 truncate">
                    {isCollapsed ? (
                      <ChevronRight className="w-3.5 h-3.5 shrink-0" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5 shrink-0" />
                    )}
                    <FolderOpen className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{item.groupLabel}</span>
                  </span>
                  <span className="font-mono text-[10px] text-indigo-500">
                    {item.entries.length} steps
                  </span>
                </button>
                {!isCollapsed && (
                  <div className="space-y-1.5 pl-1">
                    {item.entries.map(({ step, idx }) =>
                      renderStepCard(step, idx, activeNums[idx]),
                    )}
                  </div>
                )}
              </div>
            );
          })}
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
      {activeStepsCount > 0 && (
        <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50 p-2.5 space-y-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-slate-600 dark:text-slate-300">
              Animation Timeline (Space)
            </span>
            <span className="font-mono text-blue-600 dark:text-blue-400">
              t = {timelineT.toFixed(2)} / {activeStepsCount}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onTogglePlay}
              className="p-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white shrink-0 transition"
              title={isPlaying ? 'Pause animation (Space)' : 'Play transformation sequence (Space)'}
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
