/**
 * Lightweight 60fps local matrix multiplication and tween interpolation helpers
 * used strictly for interactive canvas dragging & timeline animation.
 * All authoritative linear algebra (RREF, inverses, subspaces, IMT) runs on FastAPI.
 */

export function identityMatrix(size: number): number[][] {
  return Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => (r === c ? 1 : 0)),
  );
}

export function matMul(A: number[][], B: number[][]): number[][] {
  const rows = A.length;
  const cols = B[0]?.length ?? 0;
  const inner = B.length;
  const out: number[][] = Array.from({ length: rows }, () => Array<number>(cols).fill(0));
  for (let r = 0; r < rows; r++) {
    for (let k = 0; k < inner; k++) {
      const aik = A[r][k];
      if (aik === 0) continue;
      for (let c = 0; c < cols; c++) {
        out[r][c] += aik * B[k][c];
      }
    }
  }
  return out;
}

export function lerpMatrix(A: number[][], B: number[][], alpha: number): number[][] {
  const t = Math.max(0, Math.min(1, alpha));
  return A.map((row, r) => row.map((val, c) => val + (B[r][c] - val) * t));
}

export function applyHomMatrix(M: number[][], D: number[][]): number[][] {
  const raw = matMul(M, D);
  const lastRow = raw.length - 1;
  const nCols = raw[0]?.length ?? 0;
  for (let j = 0; j < nCols; j++) {
    const w = raw[lastRow][j];
    if (Math.abs(w - 1) > 1e-9 && Math.abs(w) > 1e-9) {
      for (let r = 0; r <= lastRow; r++) {
        raw[r][j] /= w;
      }
    }
  }
  return raw;
}

/**
 * Smoothly interpolate a pipeline of homogeneous matrices at timeline position
 * `t` in `[0, stepMatrices.length]`.
 *
 * - t = 0: Identity I
 * - t in (k-1, k]: smoothly blends M_{k-1} -> A_k * M_{k-1}
 */
export function interpolatePipelineAtT(
  stepMatrices: number[][][],
  dim: 2 | 3,
  t: number,
): number[][] {
  const size = dim + 1;
  const n = stepMatrices.length;
  if (n === 0 || t <= 0) {
    return identityMatrix(size);
  }
  const clamped = Math.max(0, Math.min(n, t));
  const completed = Math.floor(clamped);
  const frac = clamped - completed;

  let M = identityMatrix(size);
  for (let i = 0; i < Math.min(completed, n); i++) {
    M = matMul(stepMatrices[i], M);
  }
  if (completed < n && frac > 1e-6) {
    const nextM = matMul(stepMatrices[completed], M);
    // Smoothstep easing for crisp visual transitions
    const eased = frac * frac * (3 - 2 * frac);
    M = lerpMatrix(M, nextM, eased);
  }
  return M;
}

/**
 * Build a 3x3 affine matrix from draggable 2D basis vectors T(e1), T(e2) and translation b.
 */
export function buildAffine2DFromBasis(
  e1: [number, number],
  e2: [number, number],
  b: [number, number] = [0, 0],
): number[][] {
  return [
    [e1[0], e2[0], b[0]],
    [e1[1], e2[1], b[1]],
    [0, 0, 1],
  ];
}
