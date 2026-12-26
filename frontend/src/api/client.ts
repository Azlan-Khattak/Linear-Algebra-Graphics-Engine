import type {
  ChallengeInfo,
  ChallengeValidateResponse,
  Dimension,
  ElementaryDecomposeResponse,
  EvaluateRequestPayload,
  EvaluateResponse,
  IterateResponse,
  LUResponse,
  NonlinearCompareResponse,
  NonlinearMapType,
  PivotingMode,
  PrecisionLabResponse,
  PresetInfo,
  RectangularResponse,
  ShapePayload,
  SolveResponse,
} from '../types/linearAlgebra';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = 'ApiError';
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {};
  if (init?.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { ...headers, ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string | Array<{ msg?: string }> };
      if (typeof body.detail === 'string') {
        detail = body.detail;
      } else if (Array.isArray(body.detail) && body.detail.length > 0) {
        detail = body.detail.map((e) => e.msg ?? 'Validation error').join('; ');
      }
    } catch {
      // ignore non-JSON errors
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  health: (signal?: AbortSignal) =>
    requestJson<{ status: string; engine: string }>('/health', { signal }),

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

  runPrecisionLab: (A: number[][], b: number[], exact_rational = true) =>
    requestJson<PrecisionLabResponse>('/api/precision-lab', {
      method: 'POST',
      body: JSON.stringify({ A, b, exact_rational }),
    }),

  runLU: (A: number[][], b?: number[] | null, pivoting = true) =>
    requestJson<LUResponse>('/api/lu', {
      method: 'POST',
      body: JSON.stringify({ A, b: b ?? null, pivoting }),
    }),

  decomposeElementary: (A: number[][]) =>
    requestJson<ElementaryDecomposeResponse>('/api/elementary-decompose', {
      method: 'POST',
      body: JSON.stringify({ A }),
    }),

  evaluateRectangular: (
    A: number[][],
    shape_name?: string,
    target_b?: number[] | null,
    signal?: AbortSignal,
  ) =>
    requestJson<RectangularResponse>('/api/rectangular', {
      method: 'POST',
      body: JSON.stringify({ A, shape_name, target_b: target_b ?? null }),
      signal,
    }),

  iteratePowers: (
    payload: {
      dim: Dimension;
      shape_name?: string;
      custom_shape?: ShapePayload | null;
      steps: Array<{ type: string; label?: string; params: Record<string, unknown> }>;
      k: number;
      compute_equilibrium?: boolean;
    },
    signal?: AbortSignal,
  ) =>
    requestJson<IterateResponse>('/api/iterate', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  nonlinearCompare: (
    map_type: NonlinearMapType,
    A?: number[][],
    b?: number[],
    signal?: AbortSignal,
  ) =>
    requestJson<NonlinearCompareResponse>('/api/nonlinear-compare', {
      method: 'POST',
      body: JSON.stringify({ map_type, A, b }),
      signal,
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
