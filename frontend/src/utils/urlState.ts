import type { Dimension, TransformSpec } from '../types/linearAlgebra';

export interface ShareableWorkspaceState {
  dim: Dimension;
  shapeName: string;
  steps: TransformSpec[];
  applyInverse: boolean;
  showPerspective: boolean;
  cameraD: number;
  overlaySwapped: boolean;
}

function makeStepId(): string {
  return `op_${Math.random().toString(36).slice(2, 9)}`;
}

export function encodeStateToUrl(state: ShareableWorkspaceState): string {
  const url = new URL(window.location.href);
  url.searchParams.set('mode', state.dim === 2 ? '2d' : '3d');
  url.searchParams.set('shape', state.shapeName);
  const compactOps = state.steps.map(({ type, label, params }) => ({
    t: type,
    l: label,
    p: params,
  }));
  url.searchParams.set('ops', JSON.stringify(compactOps));
  if (state.applyInverse) url.searchParams.set('undo', '1');
  else url.searchParams.delete('undo');
  if (state.showPerspective) {
    url.searchParams.set('persp', '1');
    url.searchParams.set('d', String(state.cameraD));
  } else {
    url.searchParams.delete('persp');
    url.searchParams.delete('d');
  }
  if (state.overlaySwapped) url.searchParams.set('swap', '1');
  else url.searchParams.delete('swap');
  return url.toString();
}

export function decodeStateFromUrl(): Partial<ShareableWorkspaceState> | null {
  const params = new URLSearchParams(window.location.search);
  if (!params.has('mode') && !params.has('ops') && !params.has('shape')) {
    return null;
  }

  const out: Partial<ShareableWorkspaceState> = {};
  const mode = params.get('mode');
  if (mode === '2d') out.dim = 2;
  else if (mode === '3d') out.dim = 3;

  const shape = params.get('shape');
  if (shape) out.shapeName = shape;

  const opsRaw = params.get('ops');
  if (opsRaw) {
    try {
      const parsed = JSON.parse(opsRaw) as Array<{
        t?: string;
        type?: string;
        l?: string;
        label?: string;
        p?: Record<string, unknown>;
        params?: Record<string, unknown>;
      }>;
      if (Array.isArray(parsed)) {
        out.steps = parsed
          .filter((item) => Boolean(item.t ?? item.type))
          .map((item) => ({
            id: makeStepId(),
            type: (item.t ?? item.type) as string,
            label: item.l ?? item.label,
            params: item.p ?? item.params ?? {},
          }));
      }
    } catch {
      // ignore malformed URL ops parameter
    }
  }

  if (params.get('undo') === '1') out.applyInverse = true;
  if (params.get('persp') === '1') out.showPerspective = true;
  if (params.get('swap') === '1') out.overlaySwapped = true;
  const dVal = Number(params.get('d'));
  if (Number.isFinite(dVal) && dVal >= 3.5 && dVal <= 25) {
    out.cameraD = dVal;
  }
  return out;
}
