import { Check, Copy, Download, FileCode2, Image as ImageIcon, Video, X } from 'lucide-react';
import { useState } from 'react';
import type { Dimension, EvaluateResponse } from '../types/linearAlgebra';
import { applyHomMatrix } from '../utils/mathLocal';

interface ExportStudioModalProps {
  open: boolean;
  onClose: () => void;
  dim: Dimension;
  evaluation: EvaluateResponse | null;
  getActiveCanvas: () => HTMLCanvasElement | null;
  onStartPlaybackForRecording: () => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function generateClean2DSvg(evaluation: EvaluateResponse): string {
  const W = 720;
  const H = 520;
  const D0 = evaluation.D_original;
  const D1 = evaluation.D_transformed;
  const allX = [...D0[0], ...D1[0], evaluation.M[0][0], evaluation.M[0][1], 0];
  const allY = [...D0[1], ...D1[1], evaluation.M[1][0], evaluation.M[1][1], 0];
  const maxAbs = Math.max(3, ...allX.map(Math.abs), ...allY.map(Math.abs)) * 1.25;
  const scale = Math.min(W, H) / (2 * maxAbs);
  const toS = (x: number, y: number): [number, number] => [W / 2 + x * scale, H / 2 - y * scale];

  const lines: string[] = [];
  // Deformed grid
  const ext = 5;
  for (let c = -ext; c <= ext; c++) {
    const vL = applyHomMatrix(evaluation.M, [[c, c], [-ext, ext], [1, 1]]);
    const [vx1, vy1] = toS(vL[0][0], vL[1][0]);
    const [vx2, vy2] = toS(vL[0][1], vL[1][1]);
    lines.push(`<line x1="${vx1.toFixed(1)}" y1="${vy1.toFixed(1)}" x2="${vx2.toFixed(1)}" y2="${vy2.toFixed(1)}" stroke="#0072B2" stroke-opacity="0.16" stroke-width="1"/>`);
    const hL = applyHomMatrix(evaluation.M, [[-ext, ext], [c, c], [1, 1]]);
    const [hx1, hy1] = toS(hL[0][0], hL[1][0]);
    const [hx2, hy2] = toS(hL[0][1], hL[1][1]);
    lines.push(`<line x1="${hx1.toFixed(1)}" y1="${hy1.toFixed(1)}" x2="${hx2.toFixed(1)}" y2="${hy2.toFixed(1)}" stroke="#0072B2" stroke-opacity="0.16" stroke-width="1"/>`);
  }

  // Axes
  const [ox, oy] = toS(0, 0);
  lines.push(`<line x1="0" y1="${oy}" x2="${W}" y2="${oy}" stroke="#94a3b8" stroke-width="1.2"/>`);
  lines.push(`<line x1="${ox}" y1="0" x2="${ox}" y2="${H}" stroke="#94a3b8" stroke-width="1.2"/>`);

  // Original shape (dashed)
  for (const [u, v] of evaluation.shape.edges) {
    const [x1, y1] = toS(D0[0][u], D0[1][u]);
    const [x2, y2] = toS(D0[0][v], D0[1][v]);
    lines.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#94a3b8" stroke-width="2" stroke-dasharray="6,4"/>`);
  }

  // Transformed shape (solid blue)
  for (const [u, v] of evaluation.shape.edges) {
    const [x1, y1] = toS(D1[0][u], D1[1][u]);
    const [x2, y2] = toS(D1[0][v], D1[1][v]);
    lines.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#0072B2" stroke-width="2.8"/>`);
  }

  // Basis vectors T(e1) & T(e2)
  const [e1x, e1y] = toS(evaluation.M[0][0], evaluation.M[1][0]);
  const [e2x, e2y] = toS(evaluation.M[0][1], evaluation.M[1][1]);
  lines.push(`<line x1="${ox}" y1="${oy}" x2="${e1x.toFixed(1)}" y2="${e1y.toFixed(1)}" stroke="#D55E00" stroke-width="3"/>`);
  lines.push(`<circle cx="${e1x.toFixed(1)}" cy="${e1y.toFixed(1)}" r="4.5" fill="#D55E00"/>`);
  lines.push(`<line x1="${ox}" y1="${oy}" x2="${e2x.toFixed(1)}" y2="${e2y.toFixed(1)}" stroke="#009E73" stroke-width="3"/>`);
  lines.push(`<circle cx="${e2x.toFixed(1)}" cy="${e2y.toFixed(1)}" r="4.5" fill="#009E73"/>`);

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  ${lines.join('\n  ')}
</svg>`;
}

function buildMarkdownReport(evaluation: EvaluateResponse): string {
  const stepLines = evaluation.steps.length
    ? evaluation.steps.map((s, i) => `${i + 1}. **A_${i + 1}**: ${s.label}`).join('\n')
    : '- Identity Matrix $I$';
  const rrefLines = evaluation.trace.steps
    .map((s) => `- Step ${s.step_num} (${s.operation_type}): \`${s.notation}\` — ${s.description}`)
    .join('\n');

  return `# Linear Algebra Transformation Report (${evaluation.dim}D · ${evaluation.shape.name})

## Pipeline Steps
${stepLines}

## Composite Matrix & Inverse (Lay Sec 2.1–2.2, 2.7)
$$${evaluation.M_equation_latex} = ${evaluation.M_latex}$$

${
  evaluation.inverse.is_invertible && evaluation.inverse.latex
    ? `$$M^{-1} = ${evaluation.inverse.latex}$$`
    : `> **Singular Matrix:** ${evaluation.inverse.reason}`
}

## Subspaces & Rank Theorem (Lay Sec 2.8–2.9)
- **Rank:** ${evaluation.diagnostics.rank} · **Nullity:** ${evaluation.diagnostics.nullity} (Rank Theorem: ${evaluation.diagnostics.rank} + ${evaluation.diagnostics.nullity} = ${evaluation.dim})
- **Invertible (IMT):** ${evaluation.diagnostics.is_invertible ? 'Yes (All Ch. 2 clauses True)' : 'No (Singular)'}
- **Col(A) Basis:** $${evaluation.diagnostics.col_basis_latex}$
- **Nul(A) Basis:** $${evaluation.diagnostics.nul_basis_latex}$

## Elementary Row-Operation Trace (${evaluation.trace.total_flops} flops)
${rrefLines || '_No row operations required._'}
`;
}

export function ExportStudioModal({
  open,
  onClose,
  dim,
  evaluation,
  getActiveCanvas,
  onStartPlaybackForRecording,
  onNotify,
}: ExportStudioModalProps) {
  const [recording, setRecording] = useState(false);
  const [copiedMd, setCopiedMd] = useState(false);

  if (!open) return null;

  const handleExportPng = () => {
    const canvas = getActiveCanvas();
    if (!canvas) {
      onNotify('No active viewport canvas available for PNG snapshot.', 'error');
      return;
    }
    canvas.toBlob((blob) => {
      if (!blob) {
        onNotify('Unable to capture canvas PNG.', 'error');
        return;
      }
      triggerDownload(blob, `la-engine-${dim}d-snapshot.png`);
      onNotify('Exported high-DPI PNG snapshot!', 'info');
    }, 'image/png');
  };

  const handleRecordWebm = () => {
    const canvas = getActiveCanvas();
    if (!canvas || typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      onNotify('Animated WebM recording is not supported in this browser.', 'error');
      return;
    }
    try {
      const stream = canvas.captureStream(60);
      const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
        ? 'video/webm;codecs=vp9'
        : 'video/webm';
      const recorder = new MediaRecorder(stream, { mimeType });
      const chunks: BlobPart[] = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = () => {
        setRecording(false);
        const blob = new Blob(chunks, { type: 'video/webm' });
        triggerDownload(blob, `la-engine-${dim}d-animation.webm`);
        onNotify('Downloaded animated WebM clip!', 'info');
      };
      setRecording(true);
      onStartPlaybackForRecording();
      recorder.start();
      const durationMs = Math.max(2200, (evaluation?.steps.length ?? 2) * 1200 + 500);
      window.setTimeout(() => {
        if (recorder.state !== 'inactive') recorder.stop();
      }, durationMs);
    } catch (err) {
      setRecording(false);
      onNotify(err instanceof Error ? err.message : 'WebM recording failed.', 'error');
    }
  };

  const handleExportSvg = () => {
    if (!evaluation || dim !== 2) {
      onNotify('Clean SVG vector export is available in 2D mode.', 'error');
      return;
    }
    const svg = generateClean2DSvg(evaluation);
    const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
    triggerDownload(blob, 'la-engine-2d-vector.svg');
    onNotify('Exported clean 2D vector SVG!', 'info');
  };

  const handleCopyReport = async () => {
    if (!evaluation) return;
    const md = buildMarkdownReport(evaluation);
    await navigator.clipboard?.writeText(md);
    setCopiedMd(true);
    onNotify('Copied Markdown/LaTeX report card to clipboard!', 'info');
    window.setTimeout(() => setCopiedMd(false), 1800);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 backdrop-blur-xs p-4">
      <div className="w-full max-w-md rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-4 py-3 border-b border-slate-200 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <Download className="w-4 h-4 text-blue-600" />
            <h2 className="text-sm font-bold text-slate-900 dark:text-white">Export Studio</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-2.5">
          <button
            type="button"
            onClick={handleExportPng}
            className="w-full flex items-center gap-3 p-3 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-blue-400 bg-slate-50/70 dark:bg-slate-800/60 text-left transition"
          >
            <ImageIcon className="w-5 h-5 text-blue-600 shrink-0" />
            <div>
              <div className="text-xs font-bold">Export High-DPI PNG</div>
              <div className="text-[11px] text-slate-500">
                Download snapshot of the current {dim}D canvas viewport.
              </div>
            </div>
          </button>

          <button
            type="button"
            disabled={recording}
            onClick={handleRecordWebm}
            className="w-full flex items-center gap-3 p-3 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-blue-400 bg-slate-50/70 dark:bg-slate-800/60 text-left transition disabled:opacity-60"
          >
            <Video className={`w-5 h-5 shrink-0 ${recording ? 'text-rose-500 animate-pulse' : 'text-indigo-600'}`} />
            <div>
              <div className="text-xs font-bold">
                {recording ? 'Recording Animation (.webm)…' : 'Record Animated WebM'}
              </div>
              <div className="text-[11px] text-slate-500">
                Captures timeline playback at 60fps via MediaRecorder.
              </div>
            </div>
          </button>

          <button
            type="button"
            disabled={dim !== 2}
            onClick={handleExportSvg}
            className="w-full flex items-center gap-3 p-3 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-blue-400 bg-slate-50/70 dark:bg-slate-800/60 text-left transition disabled:opacity-40"
          >
            <FileCode2 className="w-5 h-5 text-emerald-600 shrink-0" />
            <div>
              <div className="text-xs font-bold">Export Clean 2D SVG</div>
              <div className="text-[11px] text-slate-500">
                Publication-ready vector graphic for LaTeX/PDF reports (2D mode).
              </div>
            </div>
          </button>

          <button
            type="button"
            onClick={() => void handleCopyReport()}
            className="w-full flex items-center gap-3 p-3 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-blue-400 bg-slate-50/70 dark:bg-slate-800/60 text-left transition"
          >
            {copiedMd ? (
              <Check className="w-5 h-5 text-emerald-600 shrink-0" />
            ) : (
              <Copy className="w-5 h-5 text-amber-600 shrink-0" />
            )}
            <div>
              <div className="text-xs font-bold">Copy Markdown / LaTeX Report Card</div>
              <div className="text-[11px] text-slate-500">
                Pipeline steps, M, M⁻¹, Rank/Nullity, IMT verdict, and RREF trace.
              </div>
            </div>
          </button>
        </div>
      </div>
    </div>
  );
}
