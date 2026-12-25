import { CheckCircle2, Cpu, FlaskConical, Play, XCircle } from 'lucide-react';
import { useEffect, useState } from 'react';
import { apiClient } from '../api/client';
import type {
  Dimension,
  EvaluateResponse,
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
}

type InspectorTab = 'matrices' | 'theorems' | 'trace' | 'vertices' | 'precision';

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

export function MathInspector({
  dim,
  evaluation,
  pivoting,
  onChangePivoting,
  traceTarget,
  onChangeTraceTarget,
}: MathInspectorProps) {
  const [activeTab, setActiveTab] = useState<InspectorTab>('matrices');

  // RREF Trace scrubber vs show-all
  const [showAllSteps, setShowAllSteps] = useState(true);
  const [stepIdx, setStepIdx] = useState(0);

  // Interactive Ax = b & Span Tester
  const [queryB, setQueryB] = useState<number[]>([1, 0, 0]);
  const [solveRes, setSolveRes] = useState<SolveResponse | null>(null);
  const [solving, setSolving] = useState(false);

  // Precision Lab state
  const [labMatrix, setLabMatrix] = useState<number[][]>(PRECISION_PRESETS[0].A);
  const [labB, setLabB] = useState<number[]>(PRECISION_PRESETS[0].b);
  const [labResult, setLabResult] = useState<PrecisionLabResponse | null>(null);
  const [labLoading, setLabLoading] = useState(false);

  useEffect(() => {
    if (evaluation) {
      setStepIdx(Math.max(0, evaluation.trace.steps.length - 1));
    }
  }, [evaluation?.trace.steps.length, traceTarget, pivoting]);

  // Run Precision Lab automatically when opening the Precision tab
  useEffect(() => {
    if (activeTab === 'precision' && !labResult && !labLoading) {
      void runLab(labMatrix, labB);
    }
  }, [activeTab]);

  const handleSolveSpan = async () => {
    if (!evaluation) return;
    setSolving(true);
    try {
      const bVec = queryB.slice(0, dim);
      const res = await apiClient.solveSystem(evaluation.blocks.A, bVec, pivoting);
      setSolveRes(res);
    } finally {
      setSolving(false);
    }
  };

  const runLab = async (A: number[][], b: number[]) => {
    setLabLoading(true);
    try {
      const res = await apiClient.runPrecisionLab(A, b);
      setLabResult(res);
    } finally {
      setLabLoading(false);
    }
  };

  const tabs: Array<{ id: InspectorTab; label: string }> = [
    { id: 'matrices', label: 'Matrices & Inverse' },
    { id: 'theorems', label: 'Theorems & Subspaces (Ch. 1–2)' },
    { id: 'trace', label: 'Step-by-Step RREF Trace' },
    { id: 'vertices', label: "Vertex Data Matrices (D → D')" },
    { id: 'precision', label: 'Precision Lab (Sec 1.2)' },
  ];

  const cardCls =
    'rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm';

  return (
    <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm overflow-hidden">
      {/* Tab Strip */}
      <div className="flex overflow-x-auto border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/80 px-2 pt-2 gap-1">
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

      {/* Tab Body */}
      <div className="p-4 sm:p-5">
        {!evaluation && activeTab !== 'precision' && (
          <div className="text-sm text-slate-500 py-8 text-center">Loading mathematical diagnostics…</div>
        )}

        {/* TAB 1: Matrices & Inverse */}
        {activeTab === 'matrices' && evaluation && (
          <div className="space-y-4">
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

            {/* Interactive Ax = b & Span Tester */}
            <div className={cardCls}>
              <h3 className="text-sm font-bold mb-1">Test Span &amp; Solve Ax = b (Sec 1.3–1.5)</h3>
              <p className="text-xs text-slate-500 mb-3">
                Check whether target vector b ∈ Col(A) and display the parametric vector solution.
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

        {/* TAB 3: Step-by-Step RREF Trace */}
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
              </div>

              <div className="flex flex-wrap items-center gap-3 text-xs">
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

        {/* TAB 4: Vertex Data Matrices (D -> D') */}
        {activeTab === 'vertices' && evaluation && (
          <div className="space-y-4">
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
                        {(mat[0] ?? []).map((_, j) => (
                          <tr key={j}>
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
                        ))}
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
                          <tr key={j}>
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

        {/* TAB 5: Precision Lab (Naive vs. Partial Pivoting — Lay Sec 1.2) */}
        {activeTab === 'precision' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FlaskConical className="w-4 h-4 text-blue-600" />
                <h3 className="text-sm font-bold">
                  Floating-Point Precision Lab: Naive vs. Partial Pivoting (Lay Sec 1.2)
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

            {/* Editable Matrix + b */}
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
      </div>
    </section>
  );
}
