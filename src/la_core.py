"""Core Linear Algebra Engine implemented strictly from scratch.

Academic Scope:
    David C. Lay, Steven R. Lay, & Judi J. McDonald,
    *Linear Algebra and Its Applications (5th Edition)* — Chapters 1 & 2 ONLY.

    - Sec 1.1-1.2: Elementary row operations (Replacement, Interchange, Scaling),
      partial pivoting, Echelon Form (REF), Reduced Row Echelon Form (RREF),
      pivot positions, pivot columns.
    - Sec 1.3-1.5: Vector equations, linear combinations, span, Ax = b,
      homogeneous systems Ax = 0, parametric vector form.
    - Sec 1.7: Linear independence and explicit dependence relations.
    - Sec 1.8-1.9: Linear transformations T(x) = Ax, one-to-one, onto.
    - Sec 2.2-2.3: Matrix inverse via [A | I] ~ [I | A^-1] and the Invertible
      Matrix Theorem (IMT, Chapter 2 statements only).
    - Sec 2.4: Partitioned (block) representation of homogeneous matrices.
    - Sec 2.8-2.9: Subspaces Col A and Nul A, bases, dimension, Rank Theorem.

Constraint:
    Zero calls to ``numpy.linalg`` or ``scipy.linalg``. Zero Chapter 3+ concepts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_TOL: float = 1e-10


@dataclass
class RowOpStep:
    """Single elementary row operation recorded during row reduction."""

    step_num: int
    phase: str
    operation_type: str  # "Initial", "Interchange", "Scaling", "Replacement"
    notation: str
    description: str
    matrix: np.ndarray


@dataclass
class RREFResult:
    """Complete result of Forward (REF) + Backward (RREF) row reduction."""

    original: np.ndarray
    ref: np.ndarray
    rref: np.ndarray
    pivot_positions: list[tuple[int, int]]
    pivot_cols: list[int]
    free_cols: list[int]
    steps: list[RowOpStep]


@dataclass
class LinearSystemSolution:
    """Solution of Ax = b in parametric vector form (Sec 1.2, 1.5)."""

    is_consistent: bool
    solution_type: str  # "unique", "infinite", "inconsistent"
    particular: np.ndarray | None
    homogeneous_basis: list[np.ndarray]
    free_vars: list[int]
    rref_result: RREFResult
    parametric_latex: str


@dataclass
class InverseResult:
    """Result of Gauss-Jordan matrix inversion [A | I] ~ [I | A^-1] (Sec 2.2)."""

    is_invertible: bool
    inverse: np.ndarray | None
    steps: list[RowOpStep]
    rref_augmented: np.ndarray
    pivot_cols: list[int]
    reason: str


@dataclass
class MatrixDiagnostics:
    """Complete Chapter 1-2 structural, subspace, and IMT analysis of a matrix A."""

    shape: tuple[int, int]
    is_square: bool
    rref_result: RREFResult
    rank: int
    nullity: int
    rank_theorem_holds: bool
    col_basis: list[np.ndarray]
    nul_basis: list[np.ndarray]
    columns_linearly_independent: bool
    columns_span_rm: bool
    is_one_to_one: bool
    is_onto: bool
    is_invertible: bool
    dependence_relation: str | None
    imt_checklist: list[dict[str, Any]] = field(default_factory=list)
    geometric_collapse_description: str = ""


# ---------------------------------------------------------------------------
# Formatting & Numerical Cleanup Helpers
# ---------------------------------------------------------------------------


def clean_matrix(M: np.ndarray, tol: float = DEFAULT_TOL) -> np.ndarray:
    """Return a float64 copy with tiny near-zero values snapped to +0.0."""
    arr = np.array(M, dtype=np.float64, copy=True)
    arr[np.abs(arr) < tol] = 0.0
    # Eliminate -0.0 sign bits cleanly
    arr = np.where(arr == 0.0, 0.0, arr)
    return arr


def _fmt_num(val: float, precision: int = 3, tol: float = DEFAULT_TOL) -> str:
    """Format a scalar cleanly for LaTeX and readable row-op strings."""
    if abs(val) < tol:
        return "0"
    if abs(val - round(val)) < tol:
        return str(int(round(val)))
    s = f"{val:.{precision}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def format_matrix_latex(
    M: np.ndarray,
    aug_col: int | None = None,
    precision: int = 3,
    tol: float = DEFAULT_TOL,
) -> str:
    """Format a 2D array as a LaTeX bmatrix or augmented array.

    Args:
        M: 2D array.
        aug_col: Optional 0-based column count before the vertical partition bar
            (e.g., ``aug_col=n`` for ``[A | b]`` or ``[A | I]``).
        precision: Max decimal places.
        tol: Zero-snapping tolerance.
    """
    arr = clean_matrix(np.atleast_2d(M), tol=tol)
    rows, cols = arr.shape
    body_rows = [
        " & ".join(_fmt_num(float(arr[r, c]), precision, tol) for c in range(cols))
        for r in range(rows)
    ]
    body = r" \\ ".join(body_rows)

    if aug_col is not None and 0 < aug_col < cols:
        col_spec = "r" * aug_col + "|" + "r" * (cols - aug_col)
        return rf"\left[\begin{{array}}{{{col_spec}}} {body} \end{{array}}\right]"
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def format_vector_latex(
    v: np.ndarray,
    precision: int = 3,
    tol: float = DEFAULT_TOL,
) -> str:
    """Format a 1D vector as a LaTeX column vector."""
    vec = clean_matrix(np.asarray(v, dtype=np.float64).reshape(-1), tol=tol)
    body = r" \\ ".join(_fmt_num(float(x), precision, tol) for x in vec)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


# ---------------------------------------------------------------------------
# Sec 1.1-1.2: Elementary Row Operations, Partial Pivoting, REF & RREF
# ---------------------------------------------------------------------------


def rref_with_steps(
    A: np.ndarray,
    tol: float = DEFAULT_TOL,
    max_pivot_col: int | None = None,
) -> RREFResult:
    """Reduce matrix A to REF and RREF using elementary row operations.

    Implements Lay's Row Reduction Algorithm (Sec 1.2) with partial pivoting:
      - Forward Phase (Steps 1-4): Interchange (partial pivoting) + Replacement
        to produce an Echelon Form (REF) and identify all pivot positions.
      - Backward Phase (Step 5): Scaling (pivot -> 1) + Replacement (eliminate
        entries above each pivot) to produce the unique Reduced Row Echelon
        Form (RREF).

    Args:
        A: Input 2D matrix of shape ``(m, n)``.
        tol: Threshold below which entries are treated as zero.
        max_pivot_col: Optional upper bound (exclusive) on columns searched for
            pivots. Set to ``n`` when reducing augmented matrices ``[A | b]`` or
            ``[A | I]`` so pivoting occurs strictly within the coefficient block.

    Returns:
        ``RREFResult`` containing original matrix, REF, RREF, pivot positions,
        pivot columns, free columns, and complete elementary row-op trace.
    """
    orig = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    if orig.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {orig.shape}.")

    m, n = orig.shape
    pivot_col_limit = n if max_pivot_col is None else min(max_pivot_col, n)
    if pivot_col_limit < 0:
        raise ValueError("max_pivot_col must be non-negative.")

    M = orig.copy()
    steps: list[RowOpStep] = [
        RowOpStep(
            step_num=0,
            phase="Initial",
            operation_type="Initial",
            notation="Initial Matrix",
            description="Starting matrix before elementary row operations.",
            matrix=clean_matrix(M, tol),
        )
    ]

    pivot_positions: list[tuple[int, int]] = []
    step_counter = 0
    row = 0

    # --- FORWARD PHASE: Produce Echelon Form (REF) with Partial Pivoting ---
    for col in range(pivot_col_limit):
        if row >= m:
            break

        # Partial pivoting: select entry of largest magnitude in col at/below row
        col_slice = np.abs(M[row:, col])
        best_offset = int(np.argmax(col_slice))
        pivot_row = row + best_offset
        pivot_mag = float(col_slice[best_offset])

        if pivot_mag <= tol:
            # Column has no nonzero entry at or below current row -> free column
            M[row:, col] = 0.0
            continue

        # 1. Interchange if a better pivot lies below the current row
        if pivot_row != row:
            M[[row, pivot_row], :] = M[[pivot_row, row], :]
            step_counter += 1
            steps.append(
                RowOpStep(
                    step_num=step_counter,
                    phase="Forward Phase (REF)",
                    operation_type="Interchange",
                    notation=f"R{row + 1} <-> R{pivot_row + 1}",
                    description=(
                        f"Partial pivoting in column {col + 1}: interchange "
                        f"Row {row + 1} and Row {pivot_row + 1} to place the "
                        f"largest-magnitude entry ({_fmt_num(float(M[row, col]))}) "
                        f"in pivot position ({row + 1}, {col + 1})."
                    ),
                    matrix=clean_matrix(M, tol),
                )
            )

        pivot_val = float(M[row, col])
        pivot_positions.append((row, col))

        # 2. Replacement: zero out all entries below the pivot
        for r in range(row + 1, m):
            if abs(M[r, col]) > tol:
                factor = float(M[r, col] / pivot_val)
                M[r, :] = M[r, :] - factor * M[row, :]
                M[r, col] = 0.0
                step_counter += 1
                sign_op = "-" if factor >= 0 else "+"
                mag_str = _fmt_num(abs(factor))
                steps.append(
                    RowOpStep(
                        step_num=step_counter,
                        phase="Forward Phase (REF)",
                        operation_type="Replacement",
                        notation=f"R{r + 1} <- R{r + 1} {sign_op} ({mag_str})*R{row + 1}",
                        description=(
                            f"Eliminate entry below pivot ({row + 1}, {col + 1}) "
                            f"in Row {r + 1}."
                        ),
                        matrix=clean_matrix(M, tol),
                    )
                )

        row += 1

    ref_snapshot = clean_matrix(M, tol)

    # --- BACKWARD PHASE: Produce Reduced Row Echelon Form (RREF) ---
    for p_row, p_col in reversed(pivot_positions):
        pivot_val = float(M[p_row, p_col])

        # 3. Scaling: make the leading entry equal to 1
        if abs(pivot_val - 1.0) > tol:
            inv_pivot = 1.0 / pivot_val
            M[p_row, :] = M[p_row, :] * inv_pivot
            M[p_row, p_col] = 1.0
            step_counter += 1
            steps.append(
                RowOpStep(
                    step_num=step_counter,
                    phase="Backward Phase (RREF)",
                    operation_type="Scaling",
                    notation=f"R{p_row + 1} <- (1 / {_fmt_num(pivot_val)})*R{p_row + 1}",
                    description=(
                        f"Scale Row {p_row + 1} to turn pivot at "
                        f"({p_row + 1}, {p_col + 1}) into leading 1."
                    ),
                    matrix=clean_matrix(M, tol),
                )
            )
        else:
            M[p_row, p_col] = 1.0

        # 4. Replacement: zero out all entries above the pivot
        for r in range(p_row - 1, -1, -1):
            if abs(M[r, p_col]) > tol:
                factor = float(M[r, p_col])
                M[r, :] = M[r, :] - factor * M[p_row, :]
                M[r, p_col] = 0.0
                step_counter += 1
                sign_op = "-" if factor >= 0 else "+"
                mag_str = _fmt_num(abs(factor))
                steps.append(
                    RowOpStep(
                        step_num=step_counter,
                        phase="Backward Phase (RREF)",
                        operation_type="Replacement",
                        notation=f"R{r + 1} <- R{r + 1} {sign_op} ({mag_str})*R{p_row + 1}",
                        description=(
                            f"Eliminate entry above leading 1 at "
                            f"({p_row + 1}, {p_col + 1}) in Row {r + 1}."
                        ),
                        matrix=clean_matrix(M, tol),
                    )
                )

    rref_final = clean_matrix(M, tol)
    pivot_cols = [c for _, c in pivot_positions]
    pivot_col_set = set(pivot_cols)
    free_cols = [c for c in range(pivot_col_limit) if c not in pivot_col_set]

    return RREFResult(
        original=orig,
        ref=ref_snapshot,
        rref=rref_final,
        pivot_positions=pivot_positions,
        pivot_cols=pivot_cols,
        free_cols=free_cols,
        steps=steps,
    )


# ---------------------------------------------------------------------------
# Sec 1.3-1.5: Linear Systems Ax = b & Parametric Vector Form
# ---------------------------------------------------------------------------


def _build_null_vectors_from_rref(
    rref_mat: np.ndarray,
    pivot_positions: list[tuple[int, int]],
    free_cols: list[int],
    n_vars: int,
    tol: float = DEFAULT_TOL,
) -> list[np.ndarray]:
    """Construct the standard basis for Nul A from RREF(A) (Sec 1.5, 2.8)."""
    basis: list[np.ndarray] = []
    for f_col in free_cols:
        vec = np.zeros(n_vars, dtype=np.float64)
        vec[f_col] = 1.0
        for p_row, p_col in pivot_positions:
            vec[p_col] = -float(rref_mat[p_row, f_col])
        basis.append(clean_matrix(vec, tol))
    return basis


def _format_parametric_solution_latex(
    particular: np.ndarray | None,
    hom_basis: list[np.ndarray],
    free_vars: list[int],
    is_homogeneous: bool = False,
) -> str:
    """Format parametric vector form x = p + x_j * v_j + ... in LaTeX (Sec 1.5)."""
    if particular is None:
        return r"\text{No solution (inconsistent system: } [0 \;\cdots\; 0 \mid c],\; c \neq 0\text{)}"

    terms: list[str] = []
    if not is_homogeneous or len(hom_basis) == 0:
        terms.append(format_vector_latex(particular))

    for f_idx, vec in zip(free_vars, hom_basis):
        terms.append(rf"x_{{{f_idx + 1}}} {format_vector_latex(vec)}")

    if not terms:
        return rf"\mathbf{{x}} = {format_vector_latex(particular)}"
    return r"\mathbf{x} = " + " + ".join(terms)


def solve_linear_system(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> LinearSystemSolution:
    """Solve Ax = b via RREF on the augmented matrix [A | b] (Sec 1.2, 1.5).

    Returns consistency verdict, particular solution, homogeneous basis vectors
    (for parametric vector form), and full row-reduction trace.
    """
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    b_arr = clean_matrix(np.asarray(b, dtype=np.float64).reshape(-1, 1), tol=tol)
    if A_arr.ndim != 2:
        raise ValueError(f"Coefficient matrix A must be 2D, got shape {A_arr.shape}.")
    m, n = A_arr.shape
    if b_arr.shape[0] != m:
        raise ValueError(
            f"Dimension mismatch: A has {m} rows, but b has {b_arr.shape[0]} entries."
        )

    aug = np.hstack([A_arr, b_arr])
    res = rref_with_steps(aug, tol=tol, max_pivot_col=n)

    # Check Existence & Uniqueness Theorem (Sec 1.2 Theorem 2):
    # System is inconsistent iff a row of zeros in A has a nonzero entry in b.
    rank = len(res.pivot_positions)
    inconsistent = any(abs(float(res.rref[r, n])) > tol for r in range(rank, m))

    if inconsistent:
        return LinearSystemSolution(
            is_consistent=False,
            solution_type="inconsistent",
            particular=None,
            homogeneous_basis=[],
            free_vars=res.free_cols,
            rref_result=res,
            parametric_latex=_format_parametric_solution_latex(None, [], []),
        )

    # Particular solution: set all free variables to 0
    particular = np.zeros(n, dtype=np.float64)
    for p_row, p_col in res.pivot_positions:
        particular[p_col] = float(res.rref[p_row, n])
    particular = clean_matrix(particular, tol)

    hom_basis = _build_null_vectors_from_rref(
        res.rref, res.pivot_positions, res.free_cols, n, tol=tol
    )
    sol_type = "unique" if len(res.free_cols) == 0 else "infinite"
    is_hom = bool(np.all(np.abs(b_arr) <= tol))
    latex_str = _format_parametric_solution_latex(
        particular, hom_basis, res.free_cols, is_homogeneous=is_hom
    )

    return LinearSystemSolution(
        is_consistent=True,
        solution_type=sol_type,
        particular=particular,
        homogeneous_basis=hom_basis,
        free_vars=res.free_cols,
        rref_result=res,
        parametric_latex=latex_str,
    )


# ---------------------------------------------------------------------------
# Sec 2.2: Matrix Inverse via [A | I] ~ [I | A^-1]
# ---------------------------------------------------------------------------


def matrix_inverse(A: np.ndarray, tol: float = DEFAULT_TOL) -> InverseResult:
    """Compute A^-1 from scratch by row-reducing [A | I] to [I | A^-1] (Sec 2.2).

    Strictly implements Lay Sec 2.2 Algorithm for Finding A^-1 without calling
    ``np.linalg.inv`` or using determinants.
    """
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(
            f"Only square matrices can be inverted; received shape {A_arr.shape}."
        )

    n = A_arr.shape[0]
    aug = np.hstack([A_arr, np.eye(n, dtype=np.float64)])
    res = rref_with_steps(aug, tol=tol, max_pivot_col=n)

    left_block = res.rref[:, :n]
    right_block = res.rref[:, n:]

    is_inv = len(res.pivot_cols) == n and bool(
        np.allclose(left_block, np.eye(n, dtype=np.float64), atol=1e-7)
    )

    if is_inv:
        inv_mat = clean_matrix(right_block, tol)
        reason = (
            f"A has {n} pivot positions (full rank {n}), so [A | I] row-reduces "
            f"to [I | A^-1]. By the Invertible Matrix Theorem (Sec 2.3), A is invertible."
        )
        return InverseResult(
            is_invertible=True,
            inverse=inv_mat,
            steps=res.steps,
            rref_augmented=res.rref,
            pivot_cols=res.pivot_cols,
            reason=reason,
        )

    rank = len(res.pivot_cols)
    reason = (
        f"A has only {rank} pivot position(s) out of {n} columns, so A cannot "
        f"row-reduce to I_{n}. By the Invertible Matrix Theorem (Sec 2.3), "
        f"A is singular (not invertible)."
    )
    return InverseResult(
        is_invertible=False,
        inverse=None,
        steps=res.steps,
        rref_augmented=res.rref,
        pivot_cols=res.pivot_cols,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Sec 1.7, 2.8, 2.9: Subspaces (Col A, Nul A), Bases, Dimension, Rank Theorem
# ---------------------------------------------------------------------------


def column_space_basis(
    A: np.ndarray,
    tol: float = DEFAULT_TOL,
    rref_res: RREFResult | None = None,
) -> list[np.ndarray]:
    """Return a basis for Col A using the pivot columns of original A (Sec 2.8 Thm 13)."""
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    res = rref_res if rref_res is not None else rref_with_steps(A_arr, tol=tol)
    return [clean_matrix(A_arr[:, c].copy(), tol) for c in res.pivot_cols]


def null_space_basis(
    A: np.ndarray,
    tol: float = DEFAULT_TOL,
    rref_res: RREFResult | None = None,
) -> list[np.ndarray]:
    """Return a basis for Nul A via parametric vector form of Ax = 0 (Sec 1.5, 2.8)."""
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    res = rref_res if rref_res is not None else rref_with_steps(A_arr, tol=tol)
    return _build_null_vectors_from_rref(
        res.rref, res.pivot_positions, res.free_cols, A_arr.shape[1], tol=tol
    )


def matrix_rank(A: np.ndarray, tol: float = DEFAULT_TOL) -> int:
    """Compute rank(A) = dim(Col A) = number of pivot positions (Sec 2.9)."""
    return len(rref_with_steps(A, tol=tol).pivot_cols)


def linear_independence_check(A: np.ndarray, tol: float = DEFAULT_TOL) -> dict[str, Any]:
    """Check linear independence of the columns of A (Sec 1.7).

    Columns are linearly independent iff Ax = 0 has only the trivial solution
    (no free variables / every column is a pivot column).
    """
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    res = rref_with_steps(A_arr, tol=tol)
    nul_basis = null_space_basis(A_arr, tol=tol, rref_res=res)
    is_indep = len(res.free_cols) == 0

    dep_str: str | None = None
    if not is_indep and nul_basis:
        v = nul_basis[0]
        parts: list[str] = []
        for idx, coeff in enumerate(v):
            if abs(coeff) > tol:
                c_str = _fmt_num(float(coeff))
                parts.append(f"({c_str})*a_{idx + 1}")
        dep_str = " + ".join(parts) + " = 0"

    return {
        "is_independent": is_indep,
        "pivot_cols": res.pivot_cols,
        "free_cols": res.free_cols,
        "null_basis": nul_basis,
        "dependence_relation": dep_str,
    }


def span_check(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """Check whether b is in Span(columns of A) = Col A (Sec 1.3-1.4, 2.8)."""
    sol = solve_linear_system(A, b, tol=tol)
    return {
        "in_span": sol.is_consistent,
        "solution_type": sol.solution_type,
        "weights": sol.particular,
        "solution": sol,
    }


# ---------------------------------------------------------------------------
# Sec 2.4: Partitioned (Block) Matrix Decomposition
# ---------------------------------------------------------------------------


def partition_homogeneous_matrix(H: np.ndarray, tol: float = DEFAULT_TOL) -> dict[str, Any]:
    """Decompose a homogeneous matrix H into Lay Sec 2.4 block form.

    For an ``(n+1) x (n+1)`` homogeneous transformation matrix:
        H = [[A,   b],
             [c^T, d]]
    where A is the ``n x n`` linear block, b is the ``n x 1`` translation
    vector, c^T is the ``1 x n`` perspective row (zero for affine transforms),
    and d is the bottom-right scalar (1 for affine transforms).
    """
    H_arr = clean_matrix(np.asarray(H, dtype=np.float64), tol=tol)
    if H_arr.ndim != 2 or H_arr.shape[0] != H_arr.shape[1] or H_arr.shape[0] < 3:
        raise ValueError(
            f"Expected a square homogeneous matrix of size >= 3x3, got {H_arr.shape}."
        )
    n = H_arr.shape[0] - 1
    A = clean_matrix(H_arr[:n, :n], tol)
    b = clean_matrix(H_arr[:n, n], tol)
    c_T = clean_matrix(H_arr[n, :n], tol)
    d = float(H_arr[n, n])
    is_affine = bool(np.all(np.abs(c_T) <= tol) and abs(d - 1.0) <= tol)

    return {
        "dim": n,
        "A": A,
        "b": b,
        "c_T": c_T,
        "d": d,
        "is_affine": is_affine,
    }


# ---------------------------------------------------------------------------
# Sec 1.9, 2.3, 2.8, 2.9: Full Matrix Diagnostics & IMT Checklist
# ---------------------------------------------------------------------------


def _describe_geometric_collapse(
    m: int,
    n: int,
    rank: int,
    nullity: int,
) -> str:
    """Produce a clear geometric interpretation of Col A and Nul A (Sec 2.8-2.9)."""
    if m == 2 and n == 2:
        if rank == 2:
            return (
                "Full rank (rank = 2, nullity = 0): T maps R^2 onto all of R^2 "
                "bijectively (one-to-one and onto). No geometric collapse occurs; "
                "the transformation is invertible."
            )
        if rank == 1:
            return (
                "Rank collapse to a 1D line (rank = 1, nullity = 1): Every 2D shape "
                "is flattened onto the 1D line Col A = Span{pivot column}. Every "
                "vector in the 1D line Nul A collapses to the origin (0, 0). "
                "Information is lost permanently (not invertible)."
            )
        return (
            "Total collapse to the origin (rank = 0, nullity = 2): Every vector "
            "in R^2 maps to (0, 0). Col A = {0} and Nul A = R^2."
        )

    if m == 3 and n == 3:
        if rank == 3:
            return (
                "Full rank (rank = 3, nullity = 0): T maps R^3 onto all of R^3 "
                "bijectively (one-to-one and onto). 3D objects preserve their "
                "3D dimensionality and the transformation is invertible."
            )
        if rank == 2:
            return (
                "Rank collapse to a 2D plane (rank = 2, nullity = 1): Every 3D "
                "object is squashed flat onto the 2D plane Col A through the origin. "
                "The 1D line Nul A collapses to (0, 0, 0) (not invertible)."
            )
        if rank == 1:
            return (
                "Rank collapse to a 1D line (rank = 1, nullity = 2): Every 3D "
                "object collapses onto a 1D line Col A through the origin, while "
                "an entire 2D plane (Nul A) collapses to (0, 0, 0)."
            )
        return (
            "Total collapse to the origin (rank = 0, nullity = 3): Every vector "
            "in R^3 maps to (0, 0, 0). Col A = {0} and Nul A = R^3."
        )

    return (
        f"T maps R^{n} into R^{m}: Col A is a {rank}-dimensional subspace of R^{m}, "
        f"and Nul A is a {nullity}-dimensional subspace of R^{n} "
        f"(Rank Theorem: {rank} + {nullity} = {n})."
    )


def analyze_matrix(A: np.ndarray, tol: float = DEFAULT_TOL) -> MatrixDiagnostics:
    """Run complete Chapter 1-2 diagnostics on any m x n matrix A.

    Computes RREF, rank, nullity, Rank Theorem verification, bases for Col A
    and Nul A, one-to-one/onto mapping properties (Sec 1.9 Theorem 12), linear
    independence (Sec 1.7), and the Chapter 2 Invertible Matrix Theorem (IMT)
    checklist (Sec 2.3 Theorem 8 & Sec 2.9 Theorem 14).
    """
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    if A_arr.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {A_arr.shape}.")

    m, n = A_arr.shape
    is_square = m == n
    rref_res = rref_with_steps(A_arr, tol=tol)

    rank = len(rref_res.pivot_cols)
    nullity = len(rref_res.free_cols)
    rank_theorem_holds = (rank + nullity) == n

    col_basis = column_space_basis(A_arr, tol=tol, rref_res=rref_res)
    nul_basis = null_space_basis(A_arr, tol=tol, rref_res=rref_res)

    # Sec 1.7 & Sec 1.9 Theorem 12
    columns_indep = rank == n  # Pivot in every column -> no free variables
    columns_span = rank == m  # Pivot in every row -> spans R^m
    is_one_to_one = columns_indep
    is_onto = columns_span
    is_invertible = is_square and (rank == n)

    # Explicit linear dependence relation if columns are dependent
    dep_rel: str | None = None
    if not columns_indep and nul_basis:
        v = nul_basis[0]
        parts = [
            f"({_fmt_num(float(coeff))})*a_{idx + 1}"
            for idx, coeff in enumerate(v)
            if abs(coeff) > tol
        ]
        dep_rel = " + ".join(parts) + " = 0"

    # Build strict Chapter 2 IMT checklist for square matrices (Sec 2.3 Thm 8 + Sec 2.9)
    imt_checklist: list[dict[str, Any]] = []
    if is_square:
        rank_transpose = len(rref_with_steps(A_arr.T, tol=tol).pivot_cols)
        transpose_inv = rank_transpose == n
        imt_checklist = [
            {
                "id": "IMT (a)",
                "section": "Sec 2.3",
                "statement": "A is an invertible matrix.",
                "status": is_invertible,
            },
            {
                "id": "IMT (b)",
                "section": "Sec 2.3",
                "statement": f"A is row equivalent to the {n}x{n} identity matrix I_{n}.",
                "status": is_invertible,
            },
            {
                "id": "IMT (c)",
                "section": "Sec 2.3",
                "statement": f"A has {n} pivot positions (found {rank}).",
                "status": rank == n,
            },
            {
                "id": "IMT (d)",
                "section": "Sec 2.3",
                "statement": "The homogeneous equation Ax = 0 has only the trivial solution.",
                "status": nullity == 0,
            },
            {
                "id": "IMT (e)",
                "section": "Sec 2.3",
                "statement": "The columns of A form a linearly independent set.",
                "status": columns_indep,
            },
            {
                "id": "IMT (f)",
                "section": "Sec 2.3",
                "statement": "The linear transformation x |-> Ax is one-to-one.",
                "status": is_one_to_one,
            },
            {
                "id": "IMT (g-h)",
                "section": "Sec 2.3",
                "statement": f"The columns of A span R^{n} (Ax = b is consistent for every b in R^{n}).",
                "status": columns_span,
            },
            {
                "id": "IMT (i)",
                "section": "Sec 2.3",
                "statement": f"The linear transformation x |-> Ax maps R^{n} onto R^{n}.",
                "status": is_onto,
            },
            {
                "id": "IMT (l)",
                "section": "Sec 2.3",
                "statement": "The transpose A^T is an invertible matrix.",
                "status": transpose_inv,
            },
            {
                "id": "IMT (m-n)",
                "section": "Sec 2.9",
                "statement": f"The columns of A form a basis of R^{n}, and Col A = R^{n}.",
                "status": is_invertible,
            },
            {
                "id": "IMT (o, p, r)",
                "section": "Sec 2.9",
                "statement": f"rank(A) = dim(Col A) = {n} and dim(Nul A) = 0.",
                "status": (rank == n and nullity == 0),
            },
        ]

    geom_desc = _describe_geometric_collapse(m, n, rank, nullity)

    return MatrixDiagnostics(
        shape=(m, n),
        is_square=is_square,
        rref_result=rref_res,
        rank=rank,
        nullity=nullity,
        rank_theorem_holds=rank_theorem_holds,
        col_basis=col_basis,
        nul_basis=nul_basis,
        columns_linearly_independent=columns_indep,
        columns_span_rm=columns_span,
        is_one_to_one=is_one_to_one,
        is_onto=is_onto,
        is_invertible=is_invertible,
        dependence_relation=dep_rel,
        imt_checklist=imt_checklist,
        geometric_collapse_description=geom_desc,
    )
