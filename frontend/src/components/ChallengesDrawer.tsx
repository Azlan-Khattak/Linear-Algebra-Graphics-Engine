import { Award, CheckCircle2, HelpCircle, X, XCircle } from 'lucide-react';
import { useState } from 'react';
import { apiClient } from '../api/client';
import type {
  ChallengeInfo,
  ChallengeValidateResponse,
  Dimension,
  TransformSpec,
} from '../types/linearAlgebra';

interface ChallengesDrawerProps {
  open: boolean;
  onClose: () => void;
  challenges: ChallengeInfo[];
  dim: Dimension;
  steps: TransformSpec[];
  solvedIds: Set<string>;
  onMarkSolved: (id: string) => void;
  onSwitchDim: (dim: Dimension) => void;
}

export function ChallengesDrawer({
  open,
  onClose,
  challenges,
  dim,
  steps,
  solvedIds,
  onMarkSolved,
  onSwitchDim,
}: ChallengesDrawerProps) {
  const [results, setResults] = useState<Record<string, ChallengeValidateResponse>>({});
  const [hintsOpen, setHintsOpen] = useState<Record<string, boolean>>({});
  const [checkingId, setCheckingId] = useState<string | null>(null);

  if (!open) return null;

  const handleCheck = async (challenge: ChallengeInfo) => {
    setCheckingId(challenge.id);
    try {
      const payloadSteps = steps.map(({ type, label, params }) => ({ type, label, params }));
      const res = await apiClient.validateChallenge(challenge.id, dim, payloadSteps);
      setResults((prev) => ({ ...prev, [challenge.id]: res }));
      if (res.passed) {
        onMarkSolved(challenge.id);
      }
    } finally {
      setCheckingId(null);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-950/40 backdrop-blur-[1px]">
      <div className="w-full max-w-md bg-white dark:bg-slate-900 h-full shadow-2xl border-l border-slate-200 dark:border-slate-800 flex flex-col">
        <div className="p-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Award className="w-5 h-5 text-amber-500" />
            <div>
              <h2 className="text-sm font-bold text-slate-900 dark:text-white">
                Lay Ch. 1–2 Interactive Challenges
              </h2>
              <p className="text-[11px] text-slate-500">
                Build pipelines in the workspace and verify against FastAPI math
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500"
            aria-label="Close challenges drawer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {challenges.map((ch) => {
            const solved = solvedIds.has(ch.id);
            const res = results[ch.id];
            return (
              <div
                key={ch.id}
                className={`rounded-xl border p-3.5 space-y-2.5 transition ${
                  solved
                    ? 'border-emerald-300 dark:border-emerald-800 bg-emerald-50/40 dark:bg-emerald-950/20'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/40'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5">
                      <h3 className="text-xs font-bold text-slate-900 dark:text-white">
                        {ch.title}
                      </h3>
                      {solved && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />}
                    </div>
                    <div className="flex items-center gap-1.5 mt-0.5 text-[10px] text-slate-500">
                      <span className="px-1.5 py-0.2 rounded bg-slate-200/70 dark:bg-slate-700 font-semibold">
                        {ch.dim}D
                      </span>
                      <span>{ch.section}</span>
                      <span>·</span>
                      <span>{ch.difficulty}</span>
                    </div>
                  </div>
                  {ch.dim !== dim && (
                    <button
                      type="button"
                      onClick={() => onSwitchDim(ch.dim)}
                      className="text-[11px] font-semibold text-blue-600 dark:text-blue-400 hover:underline"
                    >
                      Switch to {ch.dim}D
                    </button>
                  )}
                </div>

                <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
                  {ch.goal}
                </p>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={checkingId === ch.id}
                    onClick={() => void handleCheck(ch)}
                    className="flex-1 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold transition disabled:opacity-50"
                  >
                    {checkingId === ch.id ? 'Checking…' : 'Check Current Pipeline'}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setHintsOpen((prev) => ({ ...prev, [ch.id]: !prev[ch.id] }))
                    }
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-xs text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
                  >
                    <HelpCircle className="w-3.5 h-3.5" />
                    Hint
                  </button>
                </div>

                {hintsOpen[ch.id] && (
                  <div className="rounded-md bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 px-2.5 py-2 text-[11px] text-amber-800 dark:text-amber-200">
                    {ch.hint}
                  </div>
                )}

                {res && (
                  <div
                    className={`rounded-md px-2.5 py-2 text-xs flex items-start gap-1.5 ${
                      res.passed
                        ? 'bg-emerald-100/80 dark:bg-emerald-950/60 text-emerald-800 dark:text-emerald-200'
                        : 'bg-rose-100/80 dark:bg-rose-950/60 text-rose-800 dark:text-rose-200'
                    }`}
                  >
                    {res.passed ? (
                      <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                    ) : (
                      <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
                    )}
                    <span>{res.feedback}</span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
