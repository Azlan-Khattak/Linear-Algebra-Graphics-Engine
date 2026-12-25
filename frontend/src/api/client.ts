import type {
  ChallengeInfo,
  ChallengeValidateResponse,
  Dimension,
  EvaluateRequestPayload,
  EvaluateResponse,
  PivotingMode,
  PrecisionLabResponse,
  PresetInfo,
  ShapePayload,
  SolveResponse,
} from '../types/linearAlgebra';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON errors
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getShapes: (dim: Dimension) => requestJson<ShapePayload[]>(`/api/shapes?dim=${dim}`),

  getPresets: () => requestJson<PresetInfo[]>('/api/presets'),

  evaluate: (payload: EvaluateRequestPayload, signal?: AbortSignal) =>
    requestJson<EvaluateResponse>('/api/evaluate', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  solveSystem: (A: number[][], b: number[], pivoting: PivotingMode = 'partial') =>
    requestJson<SolveResponse>('/api/solve', {
      method: 'POST',
      body: JSON.stringify({ A, b, pivoting }),
    }),

  parsePolygon: (text: string, closed = true, name = 'Custom 2D Polygon') =>
    requestJson<ShapePayload>('/api/parse/polygon', {
      method: 'POST',
      body: JSON.stringify({ text, closed, name }),
    }),

  parseSvg: (svg_text: string, name = 'Imported SVG Shape') =>
    requestJson<ShapePayload>('/api/parse/svg', {
      method: 'POST',
      body: JSON.stringify({ svg_text, name, normalize: true }),
    }),

  parseObj: (obj_text: string, name = 'Imported 3D OBJ') =>
    requestJson<ShapePayload>('/api/parse/obj', {
      method: 'POST',
      body: JSON.stringify({ obj_text, name, normalize: true }),
    }),

  runPrecisionLab: (A: number[][], b: number[]) =>
    requestJson<PrecisionLabResponse>('/api/precision-lab', {
      method: 'POST',
      body: JSON.stringify({ A, b }),
    }),

  getChallenges: () => requestJson<ChallengeInfo[]>('/api/challenges'),

  validateChallenge: (
    challengeId: string,
    dim: Dimension,
    steps: Array<{ type: string; label?: string; params: Record<string, unknown> }>,
  ) =>
    requestJson<ChallengeValidateResponse>(`/api/challenges/${challengeId}/validate`, {
      method: 'POST',
      body: JSON.stringify({ dim, steps }),
    }),
};
