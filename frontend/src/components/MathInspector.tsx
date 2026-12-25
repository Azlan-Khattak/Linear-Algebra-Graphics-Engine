import {
  CheckCircle2,
  Cpu,
  FlaskConical,
  Layers,
  Play,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { apiClient } from '../api/client';
import { useHighlight } from '../context/HighlightContext';
import type {
  Dimension,
  ElementaryDecomposeResponse,
  EvaluateResponse,
  LUFlopPoint,
  LUResponse,
  PivotingMode,
  PrecisionLabResponse,
  SolveResponse,
  TraceTarget,
} from '../types/linearAlgebra';
import { MathBlock } from './MathBlock';

interface MathInspectorProps {
  dim: Dimension;
  evaluation: EvaluateResponse | null;
  pivoting: PivotingMode;
  onChangePivoting: (p: PivotingMode) => void;
  traceTarget: TraceTarget;
  onChangeTraceTarget: (t: TraceTarget) => void;
  exactRational: boolean;
  onToggleExactRational: (v: boolean) => void;
  onLoadElementarySteps: (
    steps: Array<{ type: string; label?: string; params: Record<string, unknown> }>,
    groupLabel: string,
  ) => void;
  onSolutionSetChange?: (sol: SolveResponse | null) => void;
  onNotify?: (msg: string, tone?: 'info' | 'error') => void;
}

type InspectorTab = 'matrices' | 'theorems' | 'trace' | 'vertices' | 'precision' | 'lu';

const PRECISION_PRESETS: Array<{
  label: string;
  desc: string;
  A: number[][];
  b: number[];
}> = [
  {
    label: 'Tiny Pivot (1e-14)',
    desc: 'Classic Lay Sec 1.2 numerical instability: naive elimination divides by 10⁻¹⁴.',
    A: [
      [1e-14, 1],
      [1, 1],
    ],
    b: [1, 2],
  },
  {
    label: 'Extreme Pivot (1e-15)',
    desc: 'Even smaller pivot causes total loss of significant digits without partial pivoting.',
    A: [
      [1e-15, 2],
      [1, 3],
    ],
    b: [2, 4],
  },
  {
    label: '3×3 Tiny Diagonal',
    desc: '3×3 system where partial pivoting swaps Row 1 & Row 3 to preserve accuracy.',
    A: [
      [1e-13, 1, 2],
      [1, 1, 1],
      [2, -1, 3],
    ],
    b: [3, 3, 4],
  },
];

function LUFlopChart({ points }: { points: LUFlopPoint[] }) {
  if (points.length === 0) return null;
  const maxFlops = Math.max(1, ...points.map((p) => Math.max(p.repeated_ge_flops, p.lu_total_flops)));
  const W = 540;
  const H = 200;
  const padL = 56;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const groupW = plotW / points.length;
  const barW = Math.min(26, groupW * 0.34);

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full max-w-[600px] h-auto"
        role="img"
        aria-label="Multi-RHS Flop Race Chart comparing Repeated Elimination vs PA=LU"
      >
        {/* Horizontal gridlines */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = padT + plotH * (1 - f);
          const val = Math.round(maxFlops * f);
          return (
            <g key={f}>
              <line
                x1={padL}
                y1={y}
                x2={W - padR}
                y2={y}
                stroke="currentColor"
                strokeOpacity={0.12}
              />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                fontSize={9}
                fill="currentColor"
                opacity={0.65}
              >
                {val >= 1000 ? `${(val / 1000).toFixed(1)}k` : val}
              </text>
            </g>
          );
        })}

        {/* Paired Bars */}
        {points.map((pt, idx) => {
          const cx = padL + idx * groupW + groupW / 2;
          const hGe = (pt.repeated_ge_flops / maxFlops) * plotH;
          const hLu = (pt.lu_total_flops / maxFlops) * plotH;
          return (
            <g key={pt.rhs_count}>
              <rect
                x={cx - barW - 2}
                y={padT + plotH - hGe}
                width={barW}
                height={Math.max(2, hGe)}
                rx={3}
                fill="#D55E00"
                opacity={0.88}
              />
              <rect
                x={cx + 2}
                y={padT + plotH - hLu}
                width={barW}
                height={Math.max(2, hLu)}
                rx={3}
                fill="#009E73"
                opacity={0.92}
              />
              <text
                x={cx}
                y={H - 14}
                textAnchor="middle"
                fontSize={10}
                fill="currentColor"
                opacity={0.8}
              >
                k={pt.rhs_count}
              </text>
              <text
                x={cx}
                y={H - 3}
                textAnchor="middle"
                fontSize={8.5}
                fill="#009E73"
                fontWeight="bold"
              >
                {pt.speedup.toFixed(1)}×
              </text>
            </g>
          );
        })}
      </svg>
      <div className="flex flex-wrap items-center gap-4 text-[11px] text-slate-600 dark:text-slate-300 mt-1">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-sm bg-[#D55E00]" /> Repeated Gauss-Jordan (k solves)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-sm bg-[#009E73]" /> One-Time PA = LU + k Triangular Solves
        </span>
      </div>
    </div>
  );
}

export function MathInspector({
  dim,
  evaluation,
  pivoting,
  onChangePivoting,
  traceTarget,
  onChangeTraceTarget,
  exactRational,
  onToggleExactRational,
  onLoadElementarySteps,
  onSolutionSetChange,
  onNotify,
}: MathInspectorProps) {
  const { highlight, setHighlight } = useHighlight();
  const [activeTab, setActiveTab] = useState<InspectorTab>('matrices');

  // RREF Trace scrubber vs show-all
  const [showAllSteps, setShowAllSteps] = useState(true);
  const [stepIdx, setStepIdx] = useState(0);
  const [elemLoading, setElemLoading] = useState(false);
  const [elemPreview, setElemPreview] = useState<ElementaryDecomposeResponse | null>(null);

  // Interactive Ax = b & Span Tester
  const [queryB, setQueryB] = useState<number[]>([1, 0, 0]);
  const [solveRes, setSolveRes] = useState<SolveResponse | null>(null);
  const [solving, setSolving] = useState(false);

  // Precision Lab state
  const [labMatrix, setLabMatrix] = useState<number[][]>(PRECISION_PRESETS[0].A);
  const [labB, setLabB] = useState<number[]>(PRECISION_PRESETS[0].b);
  const [labResult, setLabResult] = useState<PrecisionLabResponse | null>(null);
  const [labLoading, setLabLoading] = useState(false);

  // LU Factorization (Sec 2.5) state
  const [luPivoting, setLuPivoting] = useState(true);
  const [luB, setLuB] = useState<number[]>([2, 1, 1]);
  const [luResult, setLuResult] = useState<LUResponse | null>(null);
  const [luLoading, setLuLoading] = useState(false);
  const [luStepIdx, setLuStepIdx] = useState(0);

  useEffect(() => {
    if (evaluation) {
      setStepIdx(Math.max(0, evaluation.trace.steps.length - 1));
    }
  }, [evaluation?.trace.steps.length, traceTarget, pivoting, exactRational]);

  useEffect(() => {
    if (activeTab === 'precision' && !labResult && !labLoading) {
      void runLab(labMatrix, labB);
    }
  }, [activeTab]);

  // Run LU automatically when opening LU tab or when active matrix A changes
  useEffect(() => {
    if (activeTab === 'lu' && evaluation) {
      void runLU(evaluation.blocks.A, luB.slice(0, dim), luPivoting);
    }
  }, [activeTab, evaluation?.blocks.A, dim, luPivoting]);

  const handleSolveSpan = async () => {
    if (!evaluation) return;
    setSolving(true);
    try {
      const bVec = queryB.slice(0, dim);
      const res = await apiClient.solveSystem(evaluation.blocks.A, bVec, pivoting);
      setSolveRes(res);
      onSolutionSetChange?.(res);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : 'Solve failed.', 'error');
    } finally {
      setSolving(false);
    }
  };

  const runLab = async (A: number[][], b: number[]) => {
    setLabLoading(true);
    try {
      const res = await apiClient.runPrecisionLab(A, b, true);
      setLabResult(res);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : 'Precision lab failed.', 'error');
    } finally {
      setLabLoading(false);
    }
  };

  const runLU = async (A: number[][], bVec: number[], piv: boolean) => {
    setLuLoading(true);
    try {
      const res = await apiClient.runLU(A, bVec, piv);
      setLuResult(res);
      setLuStepIdx(Math.max(0, (res.solve?.steps.length ?? 1) - 1));
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : 'LU factorization failed.', 'error');
    } finally {
      setLuLoading(false);
    }
  };

  const handleDecomposeElementary = async () => {
    if (!evaluation) return;
    setElemLoading(true);
    try {
      const res = await apiClient.decomposeElementary(evaluation.blocks.A);
      setElemPreview(res);
      if (!res.is_invertible) {
        onNotify?.('Linear block A is singular — cannot factor into invertible elementary matrices.', 'error');
      } else if (res.pipeline_steps.length === 0) {
        onNotify?.('A is already the Identity matrix I (0 elementary factors needed).', 'info');
      } else {
        onLoadElementarySteps(res.pipeline_steps, `Elementary Factors (${res.pipeline_steps.length})`);
      }
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : 'Elementary decomposition failed.', 'error');
    } finally {
      setElemLoading(false);
    }
  };

  const tabs: Array<{ id: InspectorTab; label: string }> = [
    { id: 'matrices', label: 'Matrices & Inverse' },
    { id: 'theorems', label: 'Theorems & Subspaces (Ch. 1–2)' },
    { id: 'trace', label: 'Step-by-Step RREF Trace' },
    { id: 'vertices', label: "Vertex Data Matrices (D → D')" },
    { id: 'precision', label: 'Precision Lab (Sec 1.2)' },
    { id: 'lu', label: 'LU Factorization (Sec. 2.5)' },
  ];

  const cardCls =
    'rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm';

  const colChips: Array<{ col: 0 | 1 | 2 | 'b'; label: string; color: string }> =
    dim === 2
      ? [
          { col: 0, label: 'Col 1 · T(e₁)', color: '#D55E00' },
          { col: 1, label: 'Col 2 · T(e₂)', color: '#009E73' },
          { col: 'b', label: 'Shift b', color: '#CC79A7' },
        ]
      : [
          { col: 0, label: 'Col 1 · T(e₁)', color: '#D55E00' },
          { col: 1, label: 'Col 2 · T(e₂)', color: '#009E73' },
          { col: 2, label: 'Col 3 · T(e₃)', color: '#CC79A7' },
          { col: 'b', label: 'Shift b', color: '#E69F00' },
        ];

  return (
    <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm overflow-hidden">
      {/* Tab Strip + Subtle Performance Badge */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/80 px-2 pt-2">
        <div className="flex overflow-x-auto gap-1">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`px-3.5 py-2 text-xs font-semibold rounded-t-lg border-b-2 whitespace-nowrap transition ${
                activeTab === tab.id
                  ? 'border-blue-600 text-blue-600 dark:text-blue-400 bg-white dark:bg-slate-900'
                  : 'border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {evaluation && (
          <div className="hidden sm:inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500 dark:text-slate-400 px-2.5 pb-1.5">
            <Cpu className="w-3.5 h-3.5 text-blue-500" />
            <span>
              Solve: {(evaluation.compute_time_ms ?? 0).toFixed(2)} ms ·{' '}
              {evaluation.total_flops ?? evaluation.trace.total_flops} flops
            </span>
          </div>
        )}
      </div>

      {/* Tab Body */}
      <div className="p-4 sm:p-5">
        {!evaluation && activeTab !== 'precision' && (
          <div className="text-sm text-slate-500 py-8 text-center">Loading mathematical diagnostics…</div>
        )}

        {/* TAB 1: Matrices & Inverse */}
        {activeTab === 'matrices' && evaluation && (
          <div className="space-y-4">
            {/* Bidirectional Column Hover Cross-Highlight Bar */}
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-slate-500 dark:text-slate-400 font-medium">
                Hover column to highlight on canvas:
              </span>
              {colChips.map((chip) => {
                const isActive = highlight?.kind === 'column' && highlight.col === chip.col;
                return (
                  <button
                    key={String(chip.col)}
                    type="button"
                    onMouseEnter={() => setHighlight({ kind: 'column', col: chip.col })}
                    onMouseLeave={() => setHighlight(null)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-semibold transition ${
                      isActive
                        ? 'ring-2 ring-offset-1 dark:ring-offset-slate-900 shadow-sm'
                        : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70'
                    }`}
                    style={
                      isActive
                        ? { borderColor: chip.color, backgroundColor: `${chip.color}1a`, color: chip.color }
                        : undefined
                    }
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: chip.color }}
                    />
                    {chip.label}
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className={cardCls}>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-1">
                  Composite Homogeneous Matrix M (Sec 2.1 &amp; 2.7)
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                  Multiplying right-to-left applies A₁ first, then A₂, …, then Aₖ.
                </p>
                <MathBlock tex={`${evaluation.M_equation_latex} = ${evaluation.M_latex}`} />
              </div>

              <div className={cardCls}>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-1">
                  Partitioned Block Form (Sec 2.4)
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                  Affine block structure: linear block A, translation vector b, bottom row [0ᵀ 1].
                </p>
                <MathBlock
                  tex={`A = ${evaluation.blocks.A_latex}, \\qquad \\mathbf{b} = ${evaluation.blocks.b_latex}`}
                />
              </div>
            </div>

            {/* Matrix Inverse Card */}
            <div className={cardCls}>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  Matrix Inverse M⁻¹ via [M | I] ~ [I | M⁻¹] (Sec 2.2)
                </h3>
                <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                  <Cpu className="w-3 h-3" /> {evaluation.inverse.total_flops} flops ({evaluation.inverse.pivoting})
                </span>
              </div>
              {evaluation.inverse.is_invertible && evaluation.inverse.latex ? (
                <>
                  <div className="rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 px-3 py-2 text-xs text-emerald-800 dark:text-emerald-300 mb-3">
                    {evaluation.inverse.reason}
                  </div>
                  <MathBlock tex={`M^{-1} = ${evaluation.inverse.latex}`} />
                </>
              ) : (
                <div className="rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800 px-3 py-2 text-xs text-rose-800 dark:text-rose-300">
                  {evaluation.inverse.reason}
                </div>
              )}
            </div>

            {/* Non-Commutativity Comparison */}
            {evaluation.M_reversed_latex && evaluation.M_diff_latex && (
              <div className={cardCls}>
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                    Non-Commutativity Comparison: Forward vs. Reversed Order (Sec 2.1)
                  </h3>
                  <span
                    className={`text-xs font-semibold px-2.5 py-0.5 rounded-full ${
                      evaluation.commutes
                        ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300'
                        : 'bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-300'
                    }`}
                  >
                    {evaluation.commutes
                      ? 'Commutative (M_fwd = M_rev)'
                      : `Non-Commutative (max |Δ| = ${evaluation.commutator_max_diff.toFixed(4)})`}
                  </span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div>
                    <div className="text-xs font-semibold text-slate-500 mb-1">Forward (M_fwd)</div>
                    <MathBlock tex={`M_{\\text{fwd}} = ${evaluation.M_latex}`} />
                  </div>
                  <div>
                    <div className="text-xs font-semibold text-slate-500 mb-1">Reversed (M_rev)</div>
                    <MathBlock tex={`M_{\\text{rev}} = ${evaluation.M_reversed_latex}`} />
                  </div>
                  <div>
                    <div className="text-xs font-semibold text-slate-500 mb-1">Difference</div>
                    <MathBlock tex={`M_{\\text{fwd}} - M_{\\text{rev}} = ${evaluation.M_diff_latex}`} />
                  </div>
                </div>
              </div>
            )}

            {/* 3D Perspective Projection Matrix P */}
            {evaluation.perspective && (
              <div className={cardCls}>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-1">
                  3D Perspective Projection Matrix P (Lay Sec 2.7)
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                  Projects homogeneous coordinates onto z = 0 from viewer (0, 0, {evaluation.perspective.d}) followed by division by w = 1 − z/d.
                </p>
                <MathBlock
                  tex={`P = \\begin{bmatrix} 1 & 0 & 0 & 0 \\\\ 0 & 1 & 0 & 0 \\\\ 0 & 0 & 0 & 0 \\\\ 0 & 0 & -1/d & 1 \\end{bmatrix} = ${evaluation.perspective.P_latex}`}
                />
              </div>
            )}
          </div>
        )}

        {/* TAB 2: Theorems & Subspaces */}
        {activeTab === 'theorems' && evaluation && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 p-3">
                <div className="text-[11px] text-slate-500">Rank · dim(Col A)</div>
                <div className="text-xl font-bold">{evaluation.diagnostics.rank}</div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 p-3">
                <div className="text-[11px] text-slate-500">Nullity · dim(Nul A)</div>
                <div className="text-xl font-bold">{evaluation.diagnostics.nullity}</div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 p-3">
                <div className="text-[11px] text-slate-500">Rank Theorem (Sec 2.9)</div>
                <div className="text-xl font-bold">
                  {evaluation.diagnostics.rank} + {evaluation.diagnostics.nullity} = {dim}
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 p-3">
                <div className="text-[11px] text-slate-500">1-to-1 / Onto (Sec 1.9)</div>
                <div
                  className={`text-xl font-bold ${
                    evaluation.diagnostics.is_one_to_one && evaluation.diagnostics.is_onto
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-rose-600 dark:text-rose-400'
                  }`}
                >
                  {evaluation.diagnostics.is_one_to_one && evaluation.diagnostics.is_onto
                    ? 'Both ✓'
                    : 'Neither ✕'}
                </div>
              </div>
            </div>

            <div
              className={`rounded-lg border px-3.5 py-2.5 text-xs ${
                evaluation.diagnostics.rank < dim
                  ? 'border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200'
                  : 'border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-950/40 text-blue-900 dark:text-blue-200'
              }`}
            >
              <strong>Geometric Interpretation:</strong> {evaluation.diagnostics.geometric_collapse_description}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className={cardCls}>
                <h3 className="text-sm font-bold mb-1">Basis for Col(A) (Sec 2.8 Thm 13)</h3>
                <p className="text-xs text-slate-500 mb-3">
                  Original pivot columns (1-based):{' '}
                  <code className="font-mono">
                    {evaluation.diagnostics.pivot_cols.length
                      ? evaluation.diagnostics.pivot_cols.map((c) => c + 1).join(', ')
                      : 'None'}
                  </code>
                </p>
                <MathBlock tex={`\\mathcal{B}_{\\text{Col}} = ${evaluation.diagnostics.col_basis_latex}`} />
              </div>

              <div className={cardCls}>
                <h3 className="text-sm font-bold mb-1">Basis for Nul(A) (Sec 1.5 &amp; 2.8)</h3>
                <p className="text-xs text-slate-500 mb-3">
                  Free variable columns (1-based):{' '}
                  <code className="font-mono">
                    {evaluation.diagnostics.free_cols.length
                      ? evaluation.diagnostics.free_cols.map((c) => c + 1).join(', ')
                      : 'None'}
                  </code>
                </p>
                <MathBlock tex={`\\mathcal{B}_{\\text{Nul}} = ${evaluation.diagnostics.nul_basis_latex}`} />
                {evaluation.diagnostics.dependence_relation && (
                  <p className="mt-2 text-xs text-amber-700 dark:text-amber-300 font-mono">
                    Dependence (Sec 1.7): {evaluation.diagnostics.dependence_relation}
                  </p>
                )}
              </div>
            </div>

            {/* IMT Checklist Table */}
            <div className={cardCls}>
              <h3 className="text-sm font-bold mb-3">
                Invertible Matrix Theorem Checklist (Lay Sec 2.3 &amp; 2.9)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-700 text-slate-500">
                      <th className="py-2 pr-3 font-semibold">Clause</th>
                      <th className="py-2 pr-3 font-semibold">Section</th>
                      <th className="py-2 pr-3 font-semibold">Equivalent Statement</th>
                      <th className="py-2 font-semibold text-right">Holds</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {evaluation.diagnostics.imt_checklist.map((item) => (
                      <tr key={item.id}>
                        <td className="py-2 pr-3 font-mono font-semibold whitespace-nowrap">{item.id}</td>
                        <td className="py-2 pr-3 text-slate-500 whitespace-nowrap">{item.section}</td>
                        <td className="py-2 pr-3">{item.statement}</td>
                        <td className="py-2 text-right whitespace-nowrap">
                          {item.status ? (
                            <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400 font-semibold">
                              <CheckCircle2 className="w-3.5 h-3.5" /> True
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-rose-600 dark:text-rose-400 font-semibold">
                              <XCircle className="w-3.5 h-3.5" /> False
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Interactive Ax = b & Span Tester (also drives 3D Parallel Solution Set) */}
            <div className={cardCls}>
              <h3 className="text-sm font-bold mb-1">Test Span &amp; Solve Ax = b (Sec 1.3–1.5)</h3>
              <p className="text-xs text-slate-500 mb-3">
                Check whether target vector b ∈ Col(A). In 3D mode with free variables, the translated solution set p + Nul(A) renders directly in the 3D scene.
              </p>
              <div className="flex flex-wrap items-end gap-2">
                {Array.from({ length: dim }, (_, i) => (
                  <label key={i} className="text-xs space-y-1">
                    <span className="text-slate-500 block">b{i + 1}</span>
                    <input
                      type="number"
                      step={0.5}
                      value={queryB[i] ?? 0}
                      onChange={(e) => {
                        const next = [...queryB];
                        next[i] = Number(e.target.value);
                        setQueryB(next);
                      }}
                      className="w-24 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                    />
                  </label>
                ))}
                <button
                  type="button"
                  disabled={solving}
                  onClick={() => void handleSolveSpan()}
                  className="px-4 py-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold transition"
                >
                  {solving ? 'Solving…' : 'Solve Ax = b'}
                </button>
              </div>
              {solveRes && (
                <div className="mt-3 space-y-2">
                  <div
                    className={`rounded-md px-3 py-2 text-xs font-medium ${
                      solveRes.is_consistent
                        ? 'bg-emerald-50 dark:bg-emerald-950/40 text-emerald-800 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800'
                        : 'bg-rose-50 dark:bg-rose-950/40 text-rose-800 dark:text-rose-300 border border-rose-200 dark:border-rose-800'
                    }`}
                  >
                    {solveRes.is_consistent
                      ? `Consistent (${solveRes.solution_type} solution): b ∈ Col(A) (${solveRes.total_flops} flops).`
                      : `Inconsistent: b ∉ Col(A) — no solution exists (${solveRes.total_flops} flops).`}
                  </div>
                  <MathBlock tex={solveRes.parametric_latex} />
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 3: Step-by-Step RREF Trace (+ Exact Rational + Elementary Matrix Decompose) */}
        {activeTab === 'trace' && evaluation && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {(
                  [
                    ['rref_A', 'RREF of A'],
                    ['inverse_A', 'Inverse [A | I]'],
                    ['inverse_M', 'Inverse [M | I]'],
                  ] as Array<[TraceTarget, string]>
                ).map(([tId, lbl]) => (
                  <button
                    key={tId}
                    type="button"
                    onClick={() => onChangeTraceTarget(tId)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition ${
                      traceTarget === tId
                        ? 'bg-blue-600 text-white border-blue-600'
                        : 'bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}

                {/* Elementary Matrix Decomposition Action */}
                <button
                  type="button"
                  disabled={elemLoading || !evaluation.diagnostics.is_invertible}
                  onClick={() => void handleDecomposeElementary()}
                  title="Factor invertible linear block A = E₁⁻¹E₂⁻¹⋯Eₖ⁻¹ (Sec 2.2) and animate each elementary shear/scale/swap"
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border border-indigo-300 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/50 text-indigo-700 dark:text-indigo-300 hover:bg-indigo-100 dark:hover:bg-indigo-900/50 disabled:opacity-45 transition"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>{elemLoading ? 'Factoring…' : 'Load Elementary Matrices into Pipeline'}</span>
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-xs">
                {/* Exact Rational vs Float64 Toggle */}
                <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-700 overflow-hidden">
                  <button
                    type="button"
                    onClick={() => onToggleExactRational(false)}
                    className={`px-2.5 py-1 font-semibold ${
                      !exactRational
                        ? 'bg-slate-900 dark:bg-blue-600 text-white'
                        : 'bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                    }`}
                  >
                    Float64
                  </button>
                  <button
                    type="button"
                    onClick={() => onToggleExactRational(true)}
                    className={`px-2.5 py-1 font-semibold ${
                      exactRational
                        ? 'bg-indigo-600 text-white'
                        : 'bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                    }`}
                  >
                    Exact ℚ
                  </button>
                </div>

                <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-700 overflow-hidden">
                  {(['partial', 'naive'] as PivotingMode[]).map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => onChangePivoting(p)}
                      className={`px-2.5 py-1 font-semibold capitalize ${
                        pivoting === p
                          ? 'bg-slate-900 dark:bg-blue-600 text-white'
                          : 'bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      {p} pivot
                    </button>
                  ))}
                </div>

                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showAllSteps}
                    onChange={(e) => setShowAllSteps(e.target.checked)}
                    className="accent-blue-600"
                  />
                  <span>Show All Steps</span>
                </label>
              </div>
            </div>

            {elemPreview && elemPreview.is_invertible && elemPreview.factors.length > 0 && (
              <div className="rounded-lg border border-indigo-200 dark:border-indigo-800 bg-indigo-50/70 dark:bg-indigo-950/30 p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <strong className="text-indigo-800 dark:text-indigo-300">
                    Elementary Factorization Loaded ({elemPreview.factors.length} factors)
                  </strong>
                  <span className="font-mono text-[11px] text-indigo-700 dark:text-indigo-400">
                    ‖A − ∏Eᵢ⁻¹‖∞ = {elemPreview.reconstruction_error?.toExponential(2)}
                  </span>
                </div>
                <MathBlock tex={elemPreview.equation_latex} />
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-400">
              <span>{evaluation.trace.summary}</span>
              <span className="font-mono font-semibold text-blue-600 dark:text-blue-400">
                Total: {evaluation.trace.total_flops} flops
              </span>
            </div>

            {showAllSteps ? (
              <div className="space-y-3">
                {evaluation.trace.steps.map((stp) => (
                  <div key={stp.step_num} className={cardCls}>
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
                      <div className="text-xs">
                        <strong className="text-slate-900 dark:text-white">Step {stp.step_num}</strong>
                        <span className="mx-1.5 text-slate-400">·</span>
                        <code className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-[11px]">
                          {stp.phase}
                        </code>
                        <span className="mx-1.5 text-slate-400">·</span>
                        <span className="font-semibold text-blue-600 dark:text-blue-400">
                          {stp.operation_type}
                        </span>
                        :{' '}
                        <code className="font-mono text-[11px] bg-blue-50 dark:bg-blue-950/50 px-1.5 py-0.5 rounded">
                          {stp.notation}
                        </code>
                      </div>
                      <span className="text-[11px] font-mono text-slate-400">
                        {stp.flops} flops
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 dark:text-slate-400 mb-2">{stp.description}</p>
                    <MathBlock tex={stp.latex} />
                  </div>
                ))}
              </div>
            ) : (
              <div className="space-y-3">
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, evaluation.trace.steps.length - 1)}
                  value={Math.min(stepIdx, Math.max(0, evaluation.trace.steps.length - 1))}
                  onChange={(e) => setStepIdx(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />
                {evaluation.trace.steps[stepIdx] && (
                  <div className={cardCls}>
                    <div className="flex items-center justify-between text-xs mb-1">
                      <strong>
                        Step {evaluation.trace.steps[stepIdx].step_num} /{' '}
                        {evaluation.trace.steps.length - 1} · {evaluation.trace.steps[stepIdx].operation_type}:{' '}
                        <code>{evaluation.trace.steps[stepIdx].notation}</code>
                      </strong>
                      <span className="font-mono text-slate-400">
                        {evaluation.trace.steps[stepIdx].flops} flops
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 mb-2">
                      {evaluation.trace.steps[stepIdx].description}
                    </p>
                    <MathBlock tex={evaluation.trace.steps[stepIdx].latex} />
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* TAB 4: Vertex Data Matrices (D -> D') with Bidirectional Row Hover */}
        {activeTab === 'vertices' && evaluation && (
          <div className="space-y-4">
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Hover any vertex row below to pulse that exact vertex on the 2D/3D canvas.
            </p>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {[
                { title: 'Original Vertices (D)', mat: evaluation.D_original },
                { title: "Transformed Vertices (D' = MD)", mat: evaluation.D_transformed },
              ].map(({ title, mat }) => (
                <div key={title} className={cardCls}>
                  <div className="flex items-center justify-between mb-2">
                    <h3 className="text-sm font-bold">{title}</h3>
                    <span className="text-[11px] font-mono text-slate-400">
                      {mat.length} × {mat[0]?.length ?? 0}
                    </span>
                  </div>
                  <div className="overflow-x-auto max-h-[300px]">
                    <table className="w-full text-xs font-mono text-right border-collapse">
                      <thead className="sticky top-0 bg-slate-50 dark:bg-slate-800">
                        <tr className="border-b border-slate-200 dark:border-slate-700 text-slate-500">
                          <th className="py-1.5 px-2 text-left">Vertex</th>
                          <th className="py-1.5 px-2">x</th>
                          <th className="py-1.5 px-2">y</th>
                          {dim === 3 && <th className="py-1.5 px-2">z</th>}
                          <th className="py-1.5 px-2">w</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                        {(mat[0] ?? []).map((_, j) => {
                          const isHi = highlight?.kind === 'vertex' && highlight.index === j;
                          return (
                            <tr
                              key={j}
                              onMouseEnter={() => setHighlight({ kind: 'vertex', index: j })}
                              onMouseLeave={() => setHighlight(null)}
                              className={`cursor-pointer transition ${
                                isHi
                                  ? 'bg-amber-100/80 dark:bg-amber-900/40 font-semibold'
                                  : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                              }`}
                            >
                              <td className="py-1.5 px-2 text-left font-sans font-medium">
                                {evaluation.shape.vertex_labels[j] ?? `v${j + 1}`}
                              </td>
                              <td className="py-1.5 px-2">{mat[0][j].toFixed(3)}</td>
                              <td className="py-1.5 px-2">{mat[1][j].toFixed(3)}</td>
                              {dim === 3 && <td className="py-1.5 px-2">{mat[2][j].toFixed(3)}</td>}
                              <td className="py-1.5 px-2 text-slate-400">
                                {mat[dim][j].toFixed(3)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              ))}
            </div>

            {evaluation.perspective && (
              <div className={cardCls}>
                <h3 className="text-sm font-bold mb-2">
                  3D Perspective Dehomogenization (w = 1 − z/d, d = {evaluation.perspective.d})
                </h3>
                <div className="overflow-x-auto max-h-[260px]">
                  <table className="w-full text-xs font-mono text-right border-collapse">
                    <thead className="sticky top-0 bg-slate-50 dark:bg-slate-800">
                      <tr className="border-b border-slate-200 dark:border-slate-700 text-slate-500">
                        <th className="py-1.5 px-2 text-left">Vertex</th>
                        <th className="py-1.5 px-2">z</th>
                        <th className="py-1.5 px-2">w = 1 − z/d</th>
                        <th className="py-1.5 px-2">x* = x/w</th>
                        <th className="py-1.5 px-2">y* = y/w</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                      {evaluation.perspective.w_factors.map((w, j) => {
                        const xs = evaluation.perspective!.projected_2d[0][j];
                        const ys = evaluation.perspective!.projected_2d[1][j];
                        return (
                          <tr
                            key={j}
                            onMouseEnter={() => setHighlight({ kind: 'vertex', index: j })}
                            onMouseLeave={() => setHighlight(null)}
                            className="hover:bg-slate-50 dark:hover:bg-slate-800/50 cursor-pointer"
                          >
                            <td className="py-1.5 px-2 text-left font-sans font-medium">
                              {evaluation.shape.vertex_labels[j] ?? `v${j + 1}`}
                            </td>
                            <td className="py-1.5 px-2">
                              {evaluation.D_transformed[2][j].toFixed(3)}
                            </td>
                            <td className="py-1.5 px-2">{w.toFixed(4)}</td>
                            <td className="py-1.5 px-2">
                              {xs === null ? 'clipped' : xs.toFixed(3)}
                            </td>
                            <td className="py-1.5 px-2">
                              {ys === null ? 'clipped' : ys.toFixed(3)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 5: Precision Lab (Naive vs. Partial Pivoting vs. Exact Q — Lay Sec 1.2) */}
        {activeTab === 'precision' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FlaskConical className="w-4 h-4 text-blue-600" />
                <h3 className="text-sm font-bold">
                  Floating-Point Precision Lab: Naive vs. Partial Pivoting vs. Exact ℚ (Lay Sec 1.2)
                </h3>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {PRECISION_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    title={p.desc}
                    onClick={() => {
                      setLabMatrix(p.A);
                      setLabB(p.b);
                      void runLab(p.A, p.b);
                    }}
                    className="px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-xs font-medium hover:border-blue-400 transition"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className={`${cardCls} flex flex-wrap items-center gap-4`}>
              <div className="space-y-1.5">
                <div className="text-[11px] font-semibold text-slate-500">Coefficient Matrix A</div>
                <div className="space-y-1">
                  {labMatrix.map((row, r) => (
                    <div key={r} className="flex gap-1.5">
                      {row.map((val, c) => (
                        <input
                          key={c}
                          type="text"
                          value={val}
                          onChange={(e) => {
                            const parsed = Number(e.target.value);
                            if (Number.isNaN(parsed)) return;
                            const next = labMatrix.map((rr) => [...rr]);
                            next[r][c] = parsed;
                            setLabMatrix(next);
                          }}
                          className="w-24 font-mono text-xs rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2 py-1"
                        />
                      ))}
                    </div>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] font-semibold text-slate-500">Vector b</div>
                <div className="space-y-1">
                  {labB.map((val, r) => (
                    <input
                      key={r}
                      type="text"
                      value={val}
                      onChange={(e) => {
                        const parsed = Number(e.target.value);
                        if (Number.isNaN(parsed)) return;
                        const next = [...labB];
                        next[r] = parsed;
                        setLabB(next);
                      }}
                      className="block w-20 font-mono text-xs rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2 py-1"
                    />
                  ))}
                </div>
              </div>

              <button
                type="button"
                disabled={labLoading}
                onClick={() => void runLab(labMatrix, labB)}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold shadow-sm transition"
              >
                <Play className="w-3.5 h-3.5" />
                {labLoading ? 'Running…' : 'Compare Pivoting'}
              </button>
            </div>

            {labResult && (
              <>
                <div className="rounded-lg border border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-950/40 px-3.5 py-2.5 text-xs text-blue-900 dark:text-blue-200">
                  <strong>Numerical Insight:</strong> {labResult.insight}
                </div>

                {/* Exact Rational Ground Truth Card */}
                {labResult.exact && (
                  <div className={`${cardCls} border-indigo-200 dark:border-indigo-800 bg-indigo-50/40 dark:bg-indigo-950/20`}>
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <h4 className="text-sm font-bold text-indigo-900 dark:text-indigo-200">
                        Exact Rational Ground Truth (fractions.Fraction in ℚ)
                      </h4>
                      <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                        {labResult.exact.naive_error_vs_exact !== null && (
                          <span className="px-2 py-0.5 rounded-full bg-rose-100 text-rose-800 dark:bg-rose-900/60 dark:text-rose-200">
                            ‖x_naive − x_ℚ‖∞ = {labResult.exact.naive_error_vs_exact.toExponential(2)}
                          </span>
                        )}
                        {labResult.exact.partial_error_vs_exact !== null && (
                          <span className="px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-200">
                            ‖x_partial − x_ℚ‖∞ = {labResult.exact.partial_error_vs_exact.toExponential(2)}
                          </span>
                        )}
                      </div>
                    </div>
                    <MathBlock tex={labResult.exact.solution_latex} />
                  </div>
                )}

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  {(
                    [
                      { key: 'naive', title: 'Naive Pivoting (No Max-Row Search)', tone: 'rose' },
                      { key: 'partial', title: 'Partial Pivoting (Lay Sec 1.2 Standard)', tone: 'emerald' },
                    ] as const
                  ).map(({ key, title, tone }) => {
                    const run = labResult[key];
                    return (
                      <div key={key} className={cardCls}>
                        <div className="flex items-center justify-between mb-2">
                          <h4 className="text-sm font-bold">{title}</h4>
                          <span
                            className={`text-[11px] font-mono font-semibold px-2 py-0.5 rounded-full ${
                              tone === 'emerald'
                                ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300'
                                : 'bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-300'
                            }`}
                          >
                            ‖Ax − b‖∞ ={' '}
                            {run.residual_inf !== null ? run.residual_inf.toExponential(2) : 'N/A'}
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-2 text-center text-xs mb-3">
                          <div className="rounded bg-slate-50 dark:bg-slate-800 p-1.5">
                            <div className="text-[10px] text-slate-400">Row Swaps</div>
                            <div className="font-mono font-bold">{run.interchanges}</div>
                          </div>
                          <div className="rounded bg-slate-50 dark:bg-slate-800 p-1.5">
                            <div className="text-[10px] text-slate-400">Steps</div>
                            <div className="font-mono font-bold">{run.step_count}</div>
                          </div>
                          <div className="rounded bg-slate-50 dark:bg-slate-800 p-1.5">
                            <div className="text-[10px] text-slate-400">Flops</div>
                            <div className="font-mono font-bold">{run.total_flops}</div>
                          </div>
                        </div>
                        <div className="text-xs font-mono text-slate-600 dark:text-slate-300 mb-2">
                          x ={' '}
                          {run.solution
                            ? `[${run.solution.map((v) => v.toPrecision(6)).join(', ')}]`
                            : 'Inconsistent'}
                        </div>
                        <MathBlock tex={run.parametric_latex} />
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 6: LU Factorization (Lay Sec 2.5) */}
        {activeTab === 'lu' && evaluation && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-blue-600" />
                <h3 className="text-sm font-bold">
                  LU Factorization with Partial Pivoting: PA = LU (Lay Sec 2.5)
                </h3>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={luPivoting}
                    onChange={(e) => setLuPivoting(e.target.checked)}
                    className="accent-blue-600"
                  />
                  <span>Partial Pivoting (P)</span>
                </label>
                {Array.from({ length: dim }, (_, i) => (
                  <label key={i} className="inline-flex items-center gap-1">
                    <span className="text-slate-500">b{i + 1}:</span>
                    <input
                      type="number"
                      step={0.5}
                      value={luB[i] ?? 0}
                      onChange={(e) => {
                        const next = [...luB];
                        next[i] = Number(e.target.value);
                        setLuB(next);
                      }}
                      className="w-16 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-1.5 py-1 text-xs font-mono"
                    />
                  </label>
                ))}
                <button
                  type="button"
                  disabled={luLoading}
                  onClick={() => void runLU(evaluation.blocks.A, luB.slice(0, dim), luPivoting)}
                  className="px-3 py-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold transition"
                >
                  {luLoading ? 'Factoring…' : 'Factor & Solve'}
                </button>
              </div>
            </div>

            {luResult && (
              <>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className={cardCls}>
                    <div className="text-xs font-bold text-slate-500 mb-2">
                      Permutation Matrix P ({luResult.row_swaps} swap{luResult.row_swaps === 1 ? '' : 's'})
                    </div>
                    <MathBlock tex={`P = ${luResult.P_latex}`} />
                  </div>
                  <div className={cardCls}>
                    <div className="text-xs font-bold text-slate-500 mb-2">
                      Unit Lower-Triangular L
                    </div>
                    <MathBlock tex={`L = ${luResult.L_latex}`} />
                  </div>
                  <div className={cardCls}>
                    <div className="text-xs font-bold text-slate-500 mb-2">
                      Upper-Triangular U ({luResult.flops} flops)
                    </div>
                    <MathBlock tex={`U = ${luResult.U_latex}`} />
                  </div>
                </div>

                <div className="rounded-lg border border-emerald-200 dark:border-emerald-800 bg-emerald-50/70 dark:bg-emerald-950/30 px-3.5 py-2 text-xs flex flex-wrap items-center justify-between gap-2">
                  <span>
                    <strong>Verification:</strong> ‖PA − LU‖∞ ={' '}
                    <code className="font-mono font-bold">
                      {luResult.reconstruction_error.toExponential(2)}
                    </code>
                    {luResult.is_singular && ' · Note: U has a zero pivot (matrix is singular).'}
                  </span>
                  <span className="font-mono text-slate-500">
                    Factor cost: {luResult.flops} flops
                  </span>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  {/* Interactive 2-Stage Triangular Solve */}
                  {luResult.solve && (
                    <div className={cardCls}>
                      <div className="flex items-center justify-between mb-2">
                        <h4 className="text-sm font-bold">
                          2-Stage Triangular Solve (Ly = Pb → Ux = y)
                        </h4>
                        <span className="text-[11px] font-mono text-blue-600 dark:text-blue-400">
                          {luResult.solve.flops} flops
                        </span>
                      </div>

                      {luResult.solve.is_singular ? (
                        <div className="text-xs text-rose-600 dark:text-rose-400">
                          U has a zero diagonal pivot — back substitution cannot produce a unique x.
                        </div>
                      ) : (
                        <>
                          <MathBlock
                            tex={`P\\mathbf{b} = ${luResult.solve.Pb_latex}, \\quad \\mathbf{y} = ${luResult.solve.y_latex}, \\quad \\mathbf{x} = ${luResult.solve.x_latex}`}
                          />
                          {luResult.solve.steps.length > 0 && (
                            <div className="mt-3 space-y-2">
                              <div className="flex items-center justify-between text-[11px] text-slate-500">
                                <span>Step Scrubber ({luStepIdx + 1}/{luResult.solve.steps.length})</span>
                                <span>{luResult.solve.steps[luStepIdx]?.phase}</span>
                              </div>
                              <input
                                type="range"
                                min={0}
                                max={Math.max(0, luResult.solve.steps.length - 1)}
                                value={Math.min(luStepIdx, Math.max(0, luResult.solve.steps.length - 1))}
                                onChange={(e) => setLuStepIdx(Number(e.target.value))}
                                className="w-full accent-blue-600"
                              />
                              <div className="space-y-1 max-h-[160px] overflow-y-auto">
                                {luResult.solve.steps.slice(0, luStepIdx + 1).map((st) => (
                                  <div
                                    key={st.step_num}
                                    className="rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 px-2.5 py-1.5 text-[11px] font-mono flex items-center justify-between gap-2"
                                  >
                                    <span className="truncate">{st.equation}</span>
                                    <span className="text-slate-400 shrink-0">{st.flops} flops</span>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  )}

                  {/* Multi-RHS Flop Race Chart */}
                  <div className={cardCls}>
                    <h4 className="text-sm font-bold mb-1">
                      Multi-RHS Flop Race: Repeated Elimination vs. PA = LU
                    </h4>
                    <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                      Factor once ({luResult.benchmark.lu_factor_flops} flops), then solve k right-hand sides at {luResult.benchmark.single_tri_solve_flops} flops each instead of {luResult.benchmark.single_ge_flops} flops each.
                    </p>
                    <LUFlopChart points={luResult.benchmark.points} />
                  </div>
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
