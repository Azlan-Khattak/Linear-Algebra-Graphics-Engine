"""Core Linear Algebra Engine implemented strictly from scratch.

Academic Scope:
    David C. Lay, Steven R. Lay, & Judi J. McDonald,
    *Linear Algebra and Its Applications (5th Edition)* — Chapters 1 & 2 ONLY.

    - Sec 1.1-1.2: Elementary row operations (Replacement, Interchange, Scaling),
      partial pivoting vs. naive pivoting, Echelon Form (REF), Reduced Row
      Echelon Form (RREF), pivot positions, pivot columns, flop counts.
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
from fractions import Fraction
from typing import Any, Literal

import numpy as np

DEFAULT_TOL: float = 1e-10
PivotingMode = Literal["partial", "naive"]


@dataclass
class RowOpStep:
    """Single elementary row operation recorded during row reduction."""

    step_num: int
    phase: str
    operation_type: str  # "Initial", "Interchange", "Scaling", "Replacement"
    notation: str
    description: str
    matrix: np.ndarray
    flops: int = 0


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
    pivoting: PivotingMode = "partial"
    total_flops: int = 0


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
    pivoting: PivotingMode = "partial"
    total_flops: int = 0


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
    if tol > 0.0:
        arr[np.abs(arr) < tol] = 0.0
    arr = np.where(arr == 0.0, 0.0, arr)
    return arr


def _fmt_num(val: float, precision: int = 3, tol: float = DEFAULT_TOL) -> str:
    """Format a scalar cleanly for LaTeX and readable row-op strings."""
    if abs(val) < tol:
        return "0"
    if abs(val) < 1e-4 and abs(val) >= tol:
        return f"{val:.2e}"
    if abs(val - round(val)) < tol:
        return str(round(val))
    s = f"{val:.{precision}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def format_matrix_latex(
    M: np.ndarray,
    aug_col: int | None = None,
    precision: int = 3,
    tol: float = DEFAULT_TOL,
) -> str:
    """Format a 2D array as a LaTeX bmatrix or augmented array."""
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
# Sec 1.1-1.2: Elementary Row Operations, Partial vs. Naive Pivoting, REF/RREF
# ---------------------------------------------------------------------------


def rref_with_steps(
    A: np.ndarray,
    tol: float = DEFAULT_TOL,
    max_pivot_col: int | None = None,
    pivoting: PivotingMode = "partial",
    record_steps: bool = True,
) -> RREFResult:
    """Reduce matrix A to REF and RREF using elementary row operations.

    Implements Lay's Row Reduction Algorithm (Sec 1.2) with selectable pivoting:
      - ``"partial"`` (default): selects the entry of largest magnitude in the
        current column at/below the active row for numerical stability.
      - ``"naive"``: selects the first entry with magnitude > ``tol`` without
        maximizing pivot magnitude (for demonstrating Lay Sec 1.2 rounding error).
    """
    if pivoting not in ("partial", "naive"):
        raise ValueError(f"Unsupported pivoting mode {pivoting!r}; expected 'partial' or 'naive'.")

    orig = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    if orig.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {orig.shape}.")

    m, n = orig.shape
    pivot_col_limit = n if max_pivot_col is None else min(max_pivot_col, n)
    if pivot_col_limit < 0:
        raise ValueError("max_pivot_col must be non-negative.")

    M = orig.copy()
    steps: list[RowOpStep] = []
    if record_steps:
        steps.append(
            RowOpStep(
                step_num=0,
                phase="Initial",
                operation_type="Initial",
                notation="Initial Matrix",
                description=f"Starting matrix before elementary row operations ({pivoting} pivoting).",
                matrix=clean_matrix(M, tol),
                flops=0,
            )
        )

    pivot_positions: list[tuple[int, int]] = []
    step_counter = 0
    total_flops = 0
    row = 0

    # --- FORWARD PHASE: Produce Echelon Form (REF) ---
    for col in range(pivot_col_limit):
        if row >= m:
            break

        col_slice = np.abs(M[row:, col])
        if pivoting == "partial":
            best_offset = int(np.argmax(col_slice))
            pivot_row = row + best_offset
            pivot_mag = float(col_slice[best_offset])
        else:
            # Naive pivoting: take the first nonzero entry at or below `row`
            pivot_row = -1
            pivot_mag = 0.0
            for offset, mag in enumerate(col_slice):
                if float(mag) > tol:
                    pivot_row = row + offset
                    pivot_mag = float(mag)
                    break

        if pivot_row < 0 or pivot_mag <= tol:
            M[row:, col] = 0.0
            continue

        # 1. Interchange if needed
        if pivot_row != row:
            M[[row, pivot_row], :] = M[[pivot_row, row], :]
            step_counter += 1
            if record_steps:
                reason_txt = (
                    f"Partial pivoting in column {col + 1}: interchange Row {row + 1} and "
                    f"Row {pivot_row + 1} to place largest-magnitude entry "
                    f"({_fmt_num(float(M[row, col]), tol=tol)}) in pivot position ({row + 1}, {col + 1})."
                    if pivoting == "partial"
                    else f"Naive pivoting in column {col + 1}: interchange Row {row + 1} with "
                    f"first nonzero row {pivot_row + 1} to clear zero pivot."
                )
                steps.append(
                    RowOpStep(
                        step_num=step_counter,
                        phase="Forward Phase (REF)",
                        operation_type="Interchange",
                        notation=f"R{row + 1} <-> R{pivot_row + 1}",
                        description=reason_txt,
                        matrix=clean_matrix(M, tol),
                        flops=0,
                    )
                )

        pivot_val = float(M[row, col])
        pivot_positions.append((row, col))

        # 2. Replacement: zero out all entries below the pivot
        active_width = n - col
        for r in range(row + 1, m):
            if abs(M[r, col]) > tol:
                factor = float(M[r, col] / pivot_val)
                M[r, col:] = M[r, col:] - factor * M[row, col:]
                M[r, col] = 0.0
                # 1 division for factor + 2 flops (mul + sub) per remaining column
                op_flops = 1 + 2 * (active_width - 1)
                total_flops += op_flops
                step_counter += 1
                if record_steps:
                    sign_op = "-" if factor >= 0 else "+"
                    mag_str = _fmt_num(abs(factor), tol=tol)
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
                            flops=op_flops,
                        )
                    )

        row += 1

    ref_snapshot = clean_matrix(M, tol)

    # --- BACKWARD PHASE: Produce Reduced Row Echelon Form (RREF) ---
    for p_row, p_col in reversed(pivot_positions):
        pivot_val = float(M[p_row, p_col])
        active_width = n - p_col

        # 3. Scaling: make the leading entry equal to 1
        if abs(pivot_val - 1.0) > tol:
            inv_pivot = 1.0 / pivot_val
            M[p_row, p_col:] = M[p_row, p_col:] * inv_pivot
            M[p_row, p_col] = 1.0
            op_flops = 1 + (active_width - 1)
            total_flops += op_flops
            step_counter += 1
            if record_steps:
                steps.append(
                    RowOpStep(
                        step_num=step_counter,
                        phase="Backward Phase (RREF)",
                        operation_type="Scaling",
                        notation=f"R{p_row + 1} <- (1 / {_fmt_num(pivot_val, tol=tol)})*R{p_row + 1}",
                        description=(
                            f"Scale Row {p_row + 1} to turn pivot at "
                            f"({p_row + 1}, {p_col + 1}) into leading 1."
                        ),
                        matrix=clean_matrix(M, tol),
                        flops=op_flops,
                    )
                )
        else:
            M[p_row, p_col] = 1.0

        # 4. Replacement: zero out all entries above the pivot
        for r in range(p_row - 1, -1, -1):
            if abs(M[r, p_col]) > tol:
                factor = float(M[r, p_col])
                M[r, p_col:] = M[r, p_col:] - factor * M[p_row, p_col:]
                M[r, p_col] = 0.0
                op_flops = 2 * (active_width - 1)
                total_flops += op_flops
                step_counter += 1
                if record_steps:
                    sign_op = "-" if factor >= 0 else "+"
                    mag_str = _fmt_num(abs(factor), tol=tol)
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
                            flops=op_flops,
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
        pivoting=pivoting,
        total_flops=total_flops,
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
    pivoting: PivotingMode = "partial",
    record_steps: bool = True,
) -> LinearSystemSolution:
    """Solve Ax = b via RREF on the augmented matrix [A | b] (Sec 1.2, 1.5)."""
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
    res = rref_with_steps(
        aug, tol=tol, max_pivot_col=n, pivoting=pivoting, record_steps=record_steps
    )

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


def compare_pivoting_precision(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-18,
) -> dict[str, Any]:
    """Compare Naive vs. Partial Pivoting on Ax = b (Lay Sec 1.2 Numerical Note).

    Uses a tight tolerance (default ``1e-18``) so tiny pivots such as ``1e-12``
    or ``1e-15`` are genuinely divided by in naive mode instead of being snapped
    to zero, exposing catastrophic cancellation vs. partial pivoting stability.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)

    naive_sol = solve_linear_system(A_arr, b_arr, tol=tol, pivoting="naive")
    partial_sol = solve_linear_system(A_arr, b_arr, tol=tol, pivoting="partial")

    def _residual_inf(sol: LinearSystemSolution) -> float | None:
        if not sol.is_consistent or sol.particular is None:
            return None
        diff = (A_arr @ sol.particular) - b_arr
        return float(np.max(np.abs(diff)))

    naive_res = _residual_inf(naive_sol)
    partial_res = _residual_inf(partial_sol)

    def _interchanges(sol: LinearSystemSolution) -> int:
        return sum(1 for s in sol.rref_result.steps if s.operation_type == "Interchange")

    if naive_res is not None and partial_res is not None:
        if naive_res > max(1e-12, partial_res * 100.0):
            insight = (
                f"Partial pivoting reduced residual error from {naive_res:.2e} to "
                f"{partial_res:.2e} by avoiding division by a tiny leading entry "
                "(Lay Sec 1.2 Numerical Note)."
            )
        else:
            insight = (
                "Both pivoting strategies achieved comparable residual accuracy on this "
                "system. Try a tiny top-left pivot such as 1e-14 to observe catastrophic cancellation."
            )
    else:
        insight = "System is inconsistent under at least one pivoting mode."

    exact_res = None
    if A_arr.shape[0] <= 8 and A_arr.shape[1] <= 8:
        try:
            exact_sol = solve_linear_system_rational(A_arr, b_arr, max_dim=8)
            if exact_sol["is_consistent"] and exact_sol["particular_float"] is not None:
                ex_vec = np.asarray(exact_sol["particular_float"], dtype=np.float64)
                naive_err = (
                    float(np.max(np.abs(naive_sol.particular - ex_vec)))
                    if naive_sol.particular is not None
                    else None
                )
                partial_err = (
                    float(np.max(np.abs(partial_sol.particular - ex_vec)))
                    if partial_sol.particular is not None
                    else None
                )
                exact_res = {
                    "is_consistent": True,
                    "solution_type": exact_sol["solution_type"],
                    "solution_str": exact_sol["particular_str"],
                    "solution_float": exact_sol["particular_float"],
                    "solution_latex": exact_sol["parametric_latex"],
                    "naive_error_vs_exact": naive_err,
                    "partial_error_vs_exact": partial_err,
                }
            else:
                exact_res = {
                    "is_consistent": False,
                    "solution_type": exact_sol["solution_type"],
                    "solution_str": None,
                    "solution_float": None,
                    "solution_latex": exact_sol["parametric_latex"],
                    "naive_error_vs_exact": None,
                    "partial_error_vs_exact": None,
                }
        except ValueError:
            exact_res = None

    return {
        "naive": {
            "is_consistent": naive_sol.is_consistent,
            "solution_type": naive_sol.solution_type,
            "solution": naive_sol.particular.tolist() if naive_sol.particular is not None else None,
            "residual_inf": naive_res,
            "total_flops": naive_sol.rref_result.total_flops,
            "interchanges": _interchanges(naive_sol),
            "step_count": len(naive_sol.rref_result.steps) - 1,
            "parametric_latex": naive_sol.parametric_latex,
            "steps": naive_sol.rref_result.steps,
        },
        "partial": {
            "is_consistent": partial_sol.is_consistent,
            "solution_type": partial_sol.solution_type,
            "solution": partial_sol.particular.tolist() if partial_sol.particular is not None else None,
            "residual_inf": partial_res,
            "total_flops": partial_sol.rref_result.total_flops,
            "interchanges": _interchanges(partial_sol),
            "step_count": len(partial_sol.rref_result.steps) - 1,
            "parametric_latex": partial_sol.parametric_latex,
            "steps": partial_sol.rref_result.steps,
        },
        "exact": exact_res,
        "insight": insight,
    }


# ---------------------------------------------------------------------------
# Sec 2.2: Matrix Inverse via [A | I] ~ [I | A^-1]
# ---------------------------------------------------------------------------


def matrix_inverse(
    A: np.ndarray,
    tol: float = DEFAULT_TOL,
    pivoting: PivotingMode = "partial",
    record_steps: bool = True,
) -> InverseResult:
    """Compute A^-1 from scratch by row-reducing [A | I] to [I | A^-1] (Sec 2.2)."""
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(
            f"Only square matrices can be inverted; received shape {A_arr.shape}."
        )

    n = A_arr.shape[0]
    aug = np.hstack([A_arr, np.eye(n, dtype=np.float64)])
    res = rref_with_steps(
        aug, tol=tol, max_pivot_col=n, pivoting=pivoting, record_steps=record_steps
    )

    left_block = res.rref[:, :n]
    right_block = res.rref[:, n:]

    is_inv = len(res.pivot_cols) == n and bool(
        np.allclose(left_block, np.eye(n, dtype=np.float64), atol=1e-7)
    )

    if is_inv:
        inv_mat = clean_matrix(right_block, tol)
        reason = (
            f"Matrix has {n} pivot positions (full rank {n}), so [M | I] row-reduces "
            f"to [I | M⁻¹]. By the Invertible Matrix Theorem (Sec 2.3), it is invertible."
        )
        return InverseResult(
            is_invertible=True,
            inverse=inv_mat,
            steps=res.steps,
            rref_augmented=res.rref,
            pivot_cols=res.pivot_cols,
            reason=reason,
            pivoting=pivoting,
            total_flops=res.total_flops,
        )

    rank = len(res.pivot_cols)
    reason = (
        f"Matrix has only {rank} pivot position(s) out of {n} columns, so it cannot "
        f"row-reduce to I_{n}. By the Invertible Matrix Theorem (Sec 2.3), "
        f"it is singular (not invertible)."
    )
    return InverseResult(
        is_invertible=False,
        inverse=None,
        steps=res.steps,
        rref_augmented=res.rref,
        pivot_cols=res.pivot_cols,
        reason=reason,
        pivoting=pivoting,
        total_flops=res.total_flops,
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
    res = (
        rref_res
        if rref_res is not None
        else rref_with_steps(A_arr, tol=tol, record_steps=False)
    )
    return [clean_matrix(A_arr[:, c].copy(), tol) for c in res.pivot_cols]


def null_space_basis(
    A: np.ndarray,
    tol: float = DEFAULT_TOL,
    rref_res: RREFResult | None = None,
) -> list[np.ndarray]:
    """Return a basis for Nul A via parametric vector form of Ax = 0 (Sec 1.5, 2.8)."""
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    res = (
        rref_res
        if rref_res is not None
        else rref_with_steps(A_arr, tol=tol, record_steps=False)
    )
    return _build_null_vectors_from_rref(
        res.rref, res.pivot_positions, res.free_cols, A_arr.shape[1], tol=tol
    )


def matrix_rank(A: np.ndarray, tol: float = DEFAULT_TOL) -> int:
    """Compute rank(A) = dim(Col A) = number of pivot positions (Sec 2.9)."""
    return len(rref_with_steps(A, tol=tol, record_steps=False).pivot_cols)


def linear_independence_check(A: np.ndarray, tol: float = DEFAULT_TOL) -> dict[str, Any]:
    """Check linear independence of the columns of A (Sec 1.7)."""
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    res = rref_with_steps(A_arr, tol=tol, record_steps=False)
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
    sol = solve_linear_system(A, b, tol=tol, record_steps=False)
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
    """Decompose a homogeneous matrix H into Lay Sec 2.4 block form."""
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
                "Full rank (rank = 2, nullity = 0): T maps ℝ² onto all of ℝ² "
                "bijectively (one-to-one and onto). No geometric collapse occurs; "
                "the transformation is invertible."
            )
        if rank == 1:
            return (
                "Rank collapse to a 1D line (rank = 1, nullity = 1): Every 2D shape "
                "is flattened onto the 1D line Col(A) = Span{pivot column}. Every "
                "vector in the 1D line Nul(A) collapses to the origin (0, 0). "
                "Information is lost permanently (not invertible)."
            )
        return (
            "Total collapse to the origin (rank = 0, nullity = 2): Every vector "
            "in ℝ² maps to (0, 0). Col(A) = {0} and Nul(A) = ℝ²."
        )

    if m == 3 and n == 3:
        if rank == 3:
            return (
                "Full rank (rank = 3, nullity = 0): T maps ℝ³ onto all of ℝ³ "
                "bijectively (one-to-one and onto). 3D objects preserve their "
                "3D dimensionality and the transformation is invertible."
            )
        if rank == 2:
            return (
                "Rank collapse to a 2D plane (rank = 2, nullity = 1): Every 3D "
                "object is squashed flat onto the 2D plane Col(A) through the origin. "
                "The 1D line Nul(A) collapses to (0, 0, 0) (not invertible)."
            )
        if rank == 1:
            return (
                "Rank collapse to a 1D line (rank = 1, nullity = 2): Every 3D "
                "object collapses onto a 1D line Col(A) through the origin, while "
                "an entire 2D plane (Nul(A)) collapses to (0, 0, 0)."
            )
        return (
            "Total collapse to the origin (rank = 0, nullity = 3): Every vector "
            "in ℝ³ maps to (0, 0, 0). Col(A) = {0} and Nul(A) = ℝ³."
        )

    return (
        f"T maps ℝ^{n} into ℝ^{m}: Col(A) is a {rank}-dimensional subspace of ℝ^{m}, "
        f"and Nul(A) is a {nullity}-dimensional subspace of ℝ^{n} "
        f"(Rank Theorem: {rank} + {nullity} = {n})."
    )


def analyze_matrix(
    A: np.ndarray,
    tol: float = DEFAULT_TOL,
    pivoting: PivotingMode = "partial",
    record_steps: bool = False,
) -> MatrixDiagnostics:
    """Run complete Chapter 1-2 diagnostics on any m x n matrix A."""
    A_arr = clean_matrix(np.asarray(A, dtype=np.float64), tol=tol)
    if A_arr.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {A_arr.shape}.")

    m, n = A_arr.shape
    is_square = m == n
    rref_res = rref_with_steps(
        A_arr, tol=tol, pivoting=pivoting, record_steps=record_steps
    )

    rank = len(rref_res.pivot_cols)
    nullity = len(rref_res.free_cols)
    rank_theorem_holds = (rank + nullity) == n

    col_basis = column_space_basis(A_arr, tol=tol, rref_res=rref_res)
    nul_basis = null_space_basis(A_arr, tol=tol, rref_res=rref_res)

    columns_indep = rank == n
    columns_span = rank == m
    is_one_to_one = columns_indep
    is_onto = columns_span
    is_invertible = is_square and (rank == n)

    dep_rel: str | None = None
    if not columns_indep and nul_basis:
        v = nul_basis[0]
        parts = [
            f"({_fmt_num(float(coeff))})*a_{idx + 1}"
            for idx, coeff in enumerate(v)
            if abs(coeff) > tol
        ]
        dep_rel = " + ".join(parts) + " = 0"

    imt_checklist: list[dict[str, Any]] = []
    if is_square:
        rank_transpose = len(
            rref_with_steps(A_arr.T, tol=tol, pivoting=pivoting, record_steps=False).pivot_cols
        )
        transpose_inv = rank_transpose == n
        r_pow = {2: "ℝ²", 3: "ℝ³", 4: "ℝ⁴"}.get(n, f"ℝ^{n}")
        i_sub = {2: "I₂", 3: "I₃", 4: "I₄"}.get(n, f"I_{n}")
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
                "statement": f"A is row equivalent to the {n}×{n} identity matrix {i_sub}.",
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
                "statement": "The linear transformation x ↦ Ax is one-to-one.",
                "status": is_one_to_one,
            },
            {
                "id": "IMT (g-h)",
                "section": "Sec 2.3",
                "statement": f"The columns of A span {r_pow} (Ax = b is consistent for every b in {r_pow}).",
                "status": columns_span,
            },
            {
                "id": "IMT (i)",
                "section": "Sec 2.3",
                "statement": f"The linear transformation x ↦ Ax maps {r_pow} onto {r_pow}.",
                "status": is_onto,
            },
            {
                "id": "IMT (l)",
                "section": "Sec 2.3",
                "statement": "The transpose Aᵀ is an invertible matrix.",
                "status": transpose_inv,
            },
            {
                "id": "IMT (m-n)",
                "section": "Sec 2.9",
                "statement": f"The columns of A form a basis of {r_pow}, and Col(A) = {r_pow}.",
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


# ---------------------------------------------------------------------------
# Sec 2.5: LU Factorization with Partial Pivoting (PA = LU) & Triangular Solve
# ---------------------------------------------------------------------------


@dataclass
class LUFactorizationResult:
    """Result of PA = LU factorization from scratch (Lay Sec 2.5)."""

    P: np.ndarray
    L: np.ndarray
    U: np.ndarray
    row_swaps: int
    is_singular: bool
    flops: int
    pivoting: bool
    reconstruction_error: float


@dataclass
class TriangularSolveStep:
    """Single substitution step in Ly = Pb or Ux = y (Lay Sec 2.5)."""

    step_num: int
    phase: str
    variable: str
    equation: str
    value: float
    flops: int


@dataclass
class LUSolveResult:
    """Result of two-stage triangular solve Ly = Pb, Ux = y."""

    is_singular: bool
    Pb: np.ndarray
    y: np.ndarray | None
    x: np.ndarray | None
    steps: list[TriangularSolveStep]
    flops: int


def lu_factorization(
    matrix: np.ndarray,
    pivoting: bool = True,
    tol: float = DEFAULT_TOL,
) -> LUFactorizationResult:
    """Compute PA = LU with optional partial pivoting strictly from scratch (Sec 2.5).

    Produces a permutation matrix P, unit lower-triangular L (ones on diagonal),
    and upper-triangular U such that P @ A = L @ U.
    """
    A = clean_matrix(np.asarray(matrix, dtype=np.float64), tol=tol)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"LU factorization requires a square matrix, got shape {A.shape}.")

    n = A.shape[0]
    U = A.copy()
    L = np.eye(n, dtype=np.float64)
    P = np.eye(n, dtype=np.float64)
    row_swaps = 0
    is_singular = False
    flops = 0

    for k in range(n):
        if pivoting:
            pivot_offset = int(np.argmax(np.abs(U[k:, k])))
            pivot_row = k + pivot_offset
        else:
            pivot_row = k

        pivot_val = float(U[pivot_row, k])
        if abs(pivot_val) <= tol:
            is_singular = True
            U[k:, k] = 0.0
            continue

        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            P[[k, pivot_row], :] = P[[pivot_row, k], :]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]
            row_swaps += 1

        pivot_val = float(U[k, k])
        active_cols = n - k - 1
        for r in range(k + 1, n):
            factor = float(U[r, k] / pivot_val)
            L[r, k] = factor
            if active_cols > 0:
                U[r, k + 1 :] = U[r, k + 1 :] - factor * U[k, k + 1 :]
            U[r, k] = 0.0
            flops += 1 + 2 * active_cols

    P_clean = clean_matrix(P, tol=tol)
    L_clean = clean_matrix(L, tol=tol)
    U_clean = clean_matrix(U, tol=tol)
    recon_err = float(np.max(np.abs((P_clean @ A) - (L_clean @ U_clean)))) if n > 0 else 0.0

    return LUFactorizationResult(
        P=P_clean,
        L=L_clean,
        U=U_clean,
        row_swaps=row_swaps,
        is_singular=is_singular,
        flops=flops,
        pivoting=pivoting,
        reconstruction_error=recon_err,
    )


def solve_via_lu(
    P: np.ndarray,
    L: np.ndarray,
    U: np.ndarray,
    b: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> LUSolveResult:
    """Solve Ax = b given PA = LU via explicit forward (Ly = Pb) & back (Ux = y) substitution."""
    P_arr = np.asarray(P, dtype=np.float64)
    L_arr = np.asarray(L, dtype=np.float64)
    U_arr = np.asarray(U, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    n = P_arr.shape[0]
    if L_arr.shape != (n, n) or U_arr.shape != (n, n) or b_arr.shape[0] != n:
        raise ValueError(
            f"Incompatible shapes for solve_via_lu: P={P_arr.shape}, L={L_arr.shape}, "
            f"U={U_arr.shape}, b={b_arr.shape}."
        )

    Pb = clean_matrix(P_arr @ b_arr, tol=tol)
    y = np.zeros(n, dtype=np.float64)
    steps: list[TriangularSolveStep] = []
    step_num = 0
    total_flops = 0

    # Stage 1: Forward substitution Ly = Pb (L has 1s on diagonal)
    for i in range(n):
        acc = float(Pb[i])
        terms: list[str] = [_fmt_num(acc, precision=4, tol=tol)]
        row_flops = 0
        for j in range(i):
            lij = float(L_arr[i, j])
            acc -= lij * float(y[j])
            row_flops += 2  # 1 multiply + 1 subtract
            if abs(lij) > tol:
                sign = "-" if lij >= 0 else "+"
                terms.append(f"{sign} ({_fmt_num(abs(lij), precision=4, tol=tol)})*y{j + 1}")
        y[i] = acc
        total_flops += row_flops
        step_num += 1
        steps.append(
            TriangularSolveStep(
                step_num=step_num,
                phase="Forward Substitution (Ly = Pb)",
                variable=f"y{i + 1}",
                equation=f"y{i + 1} = {' '.join(terms)} = {_fmt_num(float(y[i]), precision=4, tol=tol)}",
                value=float(y[i]),
                flops=row_flops,
            )
        )

    y_clean = clean_matrix(y, tol=tol)

    # Stage 2: Back substitution Ux = y
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        diag = float(U_arr[i, i])
        if abs(diag) <= tol:
            return LUSolveResult(
                is_singular=True,
                Pb=Pb,
                y=y_clean,
                x=None,
                steps=steps,
                flops=total_flops,
            )
        acc = float(y_clean[i])
        terms = [_fmt_num(acc, precision=4, tol=tol)]
        row_flops = 0
        for j in range(i + 1, n):
            uij = float(U_arr[i, j])
            acc -= uij * float(x[j])
            row_flops += 2
            if abs(uij) > tol:
                sign = "-" if uij >= 0 else "+"
                terms.append(f"{sign} ({_fmt_num(abs(uij), precision=4, tol=tol)})*x{j + 1}")
        x[i] = acc / diag
        row_flops += 1  # division by U[i, i]
        total_flops += row_flops
        step_num += 1
        rhs_expr = " ".join(terms)
        steps.append(
            TriangularSolveStep(
                step_num=step_num,
                phase="Back Substitution (Ux = y)",
                variable=f"x{i + 1}",
                equation=(
                    f"x{i + 1} = ({rhs_expr}) / {_fmt_num(diag, precision=4, tol=tol)} = "
                    f"{_fmt_num(float(x[i]), precision=4, tol=tol)}"
                ),
                value=float(x[i]),
                flops=row_flops,
            )
        )

    return LUSolveResult(
        is_singular=False,
        Pb=Pb,
        y=y_clean,
        x=clean_matrix(x, tol=tol),
        steps=steps,
        flops=total_flops,
    )


def lu_flop_benchmark(
    matrix: np.ndarray,
    rhs_counts: list[int] | None = None,
    pivoting: bool = True,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """Benchmark cumulative flops: repeated Gauss-Jordan vs. one-time PA = LU + k triangular solves."""
    counts = rhs_counts if rhs_counts is not None else [1, 10, 50, 100, 250, 500]
    A = clean_matrix(np.asarray(matrix, dtype=np.float64), tol=tol)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {A.shape}.")

    n = A.shape[0]
    lu_res = lu_factorization(A, pivoting=pivoting, tol=tol)
    probe_b = np.arange(1, n + 1, dtype=np.float64)

    # Measure one full Gauss-Jordan RREF solve on [A | b]
    piv_mode: PivotingMode = "partial" if pivoting else "naive"
    ge_sol = solve_linear_system(A, probe_b, tol=tol, pivoting=piv_mode, record_steps=False)
    single_ge_flops = max(ge_sol.rref_result.total_flops, round((2 * n**3) / 3 + 2 * n**2))

    # Measure one two-stage triangular solve (Ly = Pb, Ux = y)
    if not lu_res.is_singular:
        tri_sol = solve_via_lu(lu_res.P, lu_res.L, lu_res.U, probe_b, tol=tol)
        single_tri_flops = tri_sol.flops
    else:
        single_tri_flops = max(1, 2 * n * n - n)

    lu_factor_flops = lu_res.flops
    points: list[dict[str, Any]] = []
    for k in counts:
        ge_cum = k * single_ge_flops
        lu_cum = lu_factor_flops + k * single_tri_flops
        speedup = float(ge_cum / lu_cum) if lu_cum > 0 else 1.0
        points.append(
            {
                "rhs_count": int(k),
                "repeated_ge_flops": int(ge_cum),
                "lu_total_flops": int(lu_cum),
                "speedup": round(speedup, 2),
            }
        )

    return {
        "n": n,
        "lu_factor_flops": int(lu_factor_flops),
        "single_ge_flops": int(single_ge_flops),
        "single_tri_solve_flops": int(single_tri_flops),
        "points": points,
    }


# ---------------------------------------------------------------------------
# Sec 1.2 & 2.2: Elementary Matrix Decomposition (A = E_1^-1 E_2^-1 ... E_k^-1)
# ---------------------------------------------------------------------------


def decompose_to_elementary_matrices(
    matrix: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """Decompose square matrix A into explicit elementary matrices E_i and inverses E_i^-1.

    Every elementary row operation that reduces A -> RREF(A) corresponds to
    left-multiplication by an elementary matrix E_i:
        E_k ... E_2 E_1 A = RREF(A).
    When A is invertible (RREF(A) = I_n), then:
        A = E_1^-1 E_2^-1 ... E_k^-1.
    """
    A = clean_matrix(np.asarray(matrix, dtype=np.float64), tol=tol)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {A.shape}.")

    n = A.shape[0]
    M = A.copy()
    factors: list[dict[str, Any]] = []

    def _record_interchange(r1: int, r2: int) -> None:
        E = np.eye(n, dtype=np.float64)
        E[[r1, r2], :] = E[[r2, r1], :]
        E_inv = E.copy()  # Interchange is its own inverse
        factors.append(
            {
                "index": len(factors) + 1,
                "operation_type": "Interchange",
                "notation": f"R{r1 + 1} <-> R{r2 + 1}",
                "geometric_label": f"Swap axes {r1 + 1} ↔ {r2 + 1} (Reflection)",
                "E": clean_matrix(E, tol),
                "E_inv": clean_matrix(E_inv, tol),
                "E_latex": format_matrix_latex(E, tol=tol),
                "E_inv_latex": format_matrix_latex(E_inv, tol=tol),
                "meta": {"r1": r1, "r2": r2},
            }
        )

    def _record_scaling(r: int, scale_factor: float) -> None:
        E = np.eye(n, dtype=np.float64)
        E[r, r] = scale_factor
        inv_s = 1.0 / scale_factor
        E_inv = np.eye(n, dtype=np.float64)
        E_inv[r, r] = inv_s
        factors.append(
            {
                "index": len(factors) + 1,
                "operation_type": "Scaling",
                "notation": f"R{r + 1} <- ({_fmt_num(scale_factor, tol=tol)})*R{r + 1}",
                "geometric_label": f"Scale axis {r + 1} by {_fmt_num(inv_s, tol=tol)}",
                "E": clean_matrix(E, tol),
                "E_inv": clean_matrix(E_inv, tol),
                "E_latex": format_matrix_latex(E, tol=tol),
                "E_inv_latex": format_matrix_latex(E_inv, tol=tol),
                "meta": {"row": r, "inv_scale": inv_s},
            }
        )

    def _record_replacement(target_r: int, source_r: int, mult: float) -> None:
        # Row op: R_target <- R_target + mult * R_source
        # Inverse: R_target <- R_target - mult * R_source
        E = np.eye(n, dtype=np.float64)
        E[target_r, source_r] = mult
        E_inv = np.eye(n, dtype=np.float64)
        E_inv[target_r, source_r] = -mult
        sign_op = "+" if mult >= 0 else "-"
        factors.append(
            {
                "index": len(factors) + 1,
                "operation_type": "Replacement",
                "notation": f"R{target_r + 1} <- R{target_r + 1} {sign_op} ({_fmt_num(abs(mult), tol=tol)})*R{source_r + 1}",
                "geometric_label": f"Shear axis {target_r + 1} by {_fmt_num(-mult, tol=tol)}·x{source_r + 1}",
                "E": clean_matrix(E, tol),
                "E_inv": clean_matrix(E_inv, tol),
                "E_latex": format_matrix_latex(E, tol=tol),
                "E_inv_latex": format_matrix_latex(E_inv, tol=tol),
                "meta": {"target_r": target_r, "source_r": source_r, "inv_shear": -mult},
            }
        )

    # Forward phase with partial pivoting
    pivot_positions: list[tuple[int, int]] = []
    row = 0
    for col in range(n):
        if row >= n:
            break
        col_slice = np.abs(M[row:, col])
        best_offset = int(np.argmax(col_slice))
        pivot_row = row + best_offset
        if float(col_slice[best_offset]) <= tol:
            M[row:, col] = 0.0
            continue
        if pivot_row != row:
            M[[row, pivot_row], :] = M[[pivot_row, row], :]
            _record_interchange(row, pivot_row)
        pivot_val = float(M[row, col])
        pivot_positions.append((row, col))
        for r in range(row + 1, n):
            if abs(M[r, col]) > tol:
                factor = float(M[r, col] / pivot_val)
                M[r, col:] = M[r, col:] - factor * M[row, col:]
                M[r, col] = 0.0
                _record_replacement(r, row, -factor)
        row += 1

    # Backward phase
    for p_row, p_col in reversed(pivot_positions):
        pivot_val = float(M[p_row, p_col])
        if abs(pivot_val - 1.0) > tol:
            s = 1.0 / pivot_val
            M[p_row, p_col:] = M[p_row, p_col:] * s
            M[p_row, p_col] = 1.0
            _record_scaling(p_row, s)
        else:
            M[p_row, p_col] = 1.0
        for r in range(p_row - 1, -1, -1):
            if abs(M[r, p_col]) > tol:
                factor = float(M[r, p_col])
                M[r, p_col:] = M[r, p_col:] - factor * M[p_row, p_col:]
                M[r, p_col] = 0.0
                _record_replacement(r, p_row, -factor)

    is_invertible = len(pivot_positions) == n and bool(
        np.allclose(clean_matrix(M, tol), np.eye(n, dtype=np.float64), atol=1e-7)
    )

    reconstructed = np.eye(n, dtype=np.float64)
    if is_invertible:
        for fac in factors:
            reconstructed = reconstructed @ fac["E_inv"]
        reconstructed = clean_matrix(reconstructed, tol)
        recon_error = float(np.max(np.abs(A - reconstructed)))
    else:
        reconstructed = clean_matrix(M, tol)
        recon_error = None

    # Build ready-to-load homogeneous pipeline steps in right-to-left order:
    # pipeline [T_1, ..., T_k] composes to T_k ... T_1 = E_1^-1 E_2^-1 ... E_k^-1 = A.
    pipeline_steps: list[dict[str, Any]] = []
    if is_invertible and n in (2, 3):
        for fac in reversed(factors):
            E_inv = fac["E_inv"]
            op_type = fac["operation_type"]
            meta = fac["meta"]
            lbl = f"E{fac['index']}⁻¹: {fac['geometric_label']}"
            if n == 2:
                if op_type == "Interchange":
                    pipeline_steps.append(
                        {"type": "reflect", "label": lbl, "params": {"mode": "y_eq_x"}}
                    )
                elif op_type == "Scaling":
                    sx = float(E_inv[0, 0])
                    sy = float(E_inv[1, 1])
                    pipeline_steps.append(
                        {"type": "scale", "label": lbl, "params": {"sx": sx, "sy": sy}}
                    )
                else:
                    kx = float(E_inv[0, 1])
                    ky = float(E_inv[1, 0])
                    pipeline_steps.append(
                        {"type": "shear", "label": lbl, "params": {"kx": kx, "ky": ky}}
                    )
            else:
                if op_type == "Scaling":
                    pipeline_steps.append(
                        {
                            "type": "scale",
                            "label": lbl,
                            "params": {
                                "sx": float(E_inv[0, 0]),
                                "sy": float(E_inv[1, 1]),
                                "sz": float(E_inv[2, 2]),
                            },
                        }
                    )
                elif op_type == "Replacement":
                    tr, sr = meta["target_r"], meta["source_r"]
                    shear_keys = {
                        (0, 1): "xy",
                        (0, 2): "xz",
                        (1, 0): "yx",
                        (1, 2): "yz",
                        (2, 0): "zx",
                        (2, 1): "zy",
                    }
                    params = {"xy": 0.0, "xz": 0.0, "yx": 0.0, "yz": 0.0, "zx": 0.0, "zy": 0.0}
                    params[shear_keys[(tr, sr)]] = float(E_inv[tr, sr])
                    pipeline_steps.append({"type": "shear", "label": lbl, "params": params})
                else:
                    pipeline_steps.append(
                        {
                            "type": "custom",
                            "label": lbl,
                            "params": {"A": E_inv.tolist(), "b": [0.0, 0.0, 0.0]},
                        }
                    )

    eq_parts = " ".join(f"E_{{{f['index']}}}^{{-1}}" for f in factors) if factors else f"I_{{{n}}}"
    equation_latex = rf"A = {eq_parts}" if is_invertible else rf"\text{{Singular: }} RREF(A) \neq I_{{{n}}}"

    return {
        "is_invertible": is_invertible,
        "dim": n,
        "factors": factors,
        "reconstructed": reconstructed,
        "reconstruction_error": recon_error,
        "equation_latex": equation_latex,
        "pipeline_steps": pipeline_steps,
    }


# ---------------------------------------------------------------------------
# Sec 1.2 & 2.2: Exact Rational Arithmetic Mode (fractions.Fraction)
# ---------------------------------------------------------------------------


def _to_fraction(val: Any) -> Fraction:
    """Convert numeric or string input to an exact Fraction without float drift."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, str):
        return Fraction(val.strip())
    fval = float(val)
    if fval == 0.0:
        return Fraction(0, 1)
    # Using str(fval) preserves clean decimal literals such as 0.35 -> 7/20 and 1e-14 -> 1/10^14
    return Fraction(str(fval))


def format_fraction_str(f: Fraction) -> str:
    """Format a Fraction cleanly as 'a/b' or integer string."""
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def format_fraction_latex(f: Fraction) -> str:
    """Format a Fraction cleanly for KaTeX/LaTeX display."""
    if f.denominator == 1:
        return str(f.numerator)
    if f.numerator < 0:
        return rf"-\frac{{{-f.numerator}}}{{{f.denominator}}}"
    return rf"\frac{{{f.numerator}}}{{{f.denominator}}}"


def format_rational_matrix_latex(
    mat: list[list[Fraction]],
    aug_col: int | None = None,
) -> str:
    """Format a 2D list of Fractions as a LaTeX bmatrix or augmented array."""
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    body_rows = [
        " & ".join(format_fraction_latex(mat[r][c]) for c in range(cols))
        for r in range(rows)
    ]
    body = r" \\ ".join(body_rows)
    if aug_col is not None and 0 < aug_col < cols:
        col_spec = "r" * aug_col + "|" + "r" * (cols - aug_col)
        return rf"\left[\begin{{array}}{{{col_spec}}} {body} \end{{array}}\right]"
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def _copy_frac_mat(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    return [row[:] for row in mat]


def _frac_mat_to_float(mat: list[list[Fraction]]) -> list[list[float]]:
    return [[float(x) for x in row] for row in mat]


def _frac_mat_to_str(mat: list[list[Fraction]]) -> list[list[str]]:
    return [[format_fraction_str(x) for x in row] for row in mat]


def rref_rational_with_trace(
    matrix: np.ndarray | list[list[Any]],
    max_dim: int = 8,
    max_pivot_col: int | None = None,
    pivoting: PivotingMode = "partial",
    aug_col: int | None = None,
) -> dict[str, Any]:
    """Exact RREF using Python's fractions.Fraction (zero floating-point roundoff)."""
    rows_raw = matrix.tolist() if isinstance(matrix, np.ndarray) else list(matrix)
    m = len(rows_raw)
    if m == 0 or not isinstance(rows_raw[0], (list, tuple)):
        raise ValueError("Expected a non-empty 2D matrix.")
    n = len(rows_raw[0])
    if any(len(r) != n for r in rows_raw):
        raise ValueError("Matrix rows must all have the same length.")

    effective_col_limit = max_dim * 2 if aug_col is not None else max_dim
    if m > max_dim or n > effective_col_limit:
        raise ValueError(
            f"Exact rational mode is capped at {max_dim}×{max_dim} matrices to prevent "
            f"integer blowup; received {m}×{n}."
        )

    M: list[list[Fraction]] = [[_to_fraction(v) for v in row] for row in rows_raw]
    pivot_col_limit = n if max_pivot_col is None else min(max_pivot_col, n)
    steps: list[dict[str, Any]] = [
        {
            "step_num": 0,
            "phase": "Initial",
            "operation_type": "Initial",
            "notation": "Initial Matrix (Exact ℚ)",
            "description": "Exact rational representation using fractions.Fraction.",
            "matrix": _frac_mat_to_float(M),
            "matrix_str": _frac_mat_to_str(M),
            "latex": format_rational_matrix_latex(M, aug_col=aug_col),
            "flops": 0,
        }
    ]

    pivot_positions: list[tuple[int, int]] = []
    step_counter = 0
    total_flops = 0
    row = 0

    # Forward phase
    for col in range(pivot_col_limit):
        if row >= m:
            break
        if pivoting == "partial":
            pivot_row = max(range(row, m), key=lambda r: abs(M[r][col]))
        else:
            pivot_row = next((r for r in range(row, m) if M[r][col] != 0), -1)

        if pivot_row < 0 or M[pivot_row][col] == 0:
            continue

        if pivot_row != row:
            M[row], M[pivot_row] = M[pivot_row], M[row]
            step_counter += 1
            steps.append(
                {
                    "step_num": step_counter,
                    "phase": "Forward Phase (REF)",
                    "operation_type": "Interchange",
                    "notation": f"R{row + 1} <-> R{pivot_row + 1}",
                    "description": f"Exact interchange of Row {row + 1} and Row {pivot_row + 1}.",
                    "matrix": _frac_mat_to_float(M),
                    "matrix_str": _frac_mat_to_str(M),
                    "latex": format_rational_matrix_latex(M, aug_col=aug_col),
                    "flops": 0,
                }
            )

        pivot_val = M[row][col]
        pivot_positions.append((row, col))
        active_width = n - col
        for r in range(row + 1, m):
            if M[r][col] != 0:
                factor = M[r][col] / pivot_val
                for c in range(col, n):
                    M[r][c] = M[r][c] - factor * M[row][c]
                M[r][col] = Fraction(0, 1)
                op_flops = 1 + 2 * (active_width - 1)
                total_flops += op_flops
                step_counter += 1
                sign_op = "-" if factor >= 0 else "+"
                steps.append(
                    {
                        "step_num": step_counter,
                        "phase": "Forward Phase (REF)",
                        "operation_type": "Replacement",
                        "notation": f"R{r + 1} <- R{r + 1} {sign_op} ({format_fraction_str(abs(factor))})*R{row + 1}",
                        "description": f"Exact elimination below pivot ({row + 1}, {col + 1}) in Row {r + 1}.",
                        "matrix": _frac_mat_to_float(M),
                        "matrix_str": _frac_mat_to_str(M),
                        "latex": format_rational_matrix_latex(M, aug_col=aug_col),
                        "flops": op_flops,
                    }
                )
        row += 1

    # Backward phase
    for p_row, p_col in reversed(pivot_positions):
        pivot_val = M[p_row][p_col]
        active_width = n - p_col
        if pivot_val != 1:
            for c in range(p_col, n):
                M[p_row][c] = M[p_row][c] / pivot_val
            M[p_row][p_col] = Fraction(1, 1)
            op_flops = 1 + (active_width - 1)
            total_flops += op_flops
            step_counter += 1
            steps.append(
                {
                    "step_num": step_counter,
                    "phase": "Backward Phase (RREF)",
                    "operation_type": "Scaling",
                    "notation": f"R{p_row + 1} <- ({format_fraction_str(Fraction(1, 1) / pivot_val)})*R{p_row + 1}",
                    "description": f"Exact scaling of Row {p_row + 1} to turn pivot ({p_row + 1}, {p_col + 1}) into 1.",
                    "matrix": _frac_mat_to_float(M),
                    "matrix_str": _frac_mat_to_str(M),
                    "latex": format_rational_matrix_latex(M, aug_col=aug_col),
                    "flops": op_flops,
                }
            )
        for r in range(p_row - 1, -1, -1):
            if M[r][p_col] != 0:
                factor = M[r][p_col]
                for c in range(p_col, n):
                    M[r][c] = M[r][c] - factor * M[p_row][c]
                M[r][p_col] = Fraction(0, 1)
                op_flops = 2 * (active_width - 1)
                total_flops += op_flops
                step_counter += 1
                sign_op = "-" if factor >= 0 else "+"
                steps.append(
                    {
                        "step_num": step_counter,
                        "phase": "Backward Phase (RREF)",
                        "operation_type": "Replacement",
                        "notation": f"R{r + 1} <- R{r + 1} {sign_op} ({format_fraction_str(abs(factor))})*R{p_row + 1}",
                        "description": f"Exact elimination above leading 1 at ({p_row + 1}, {p_col + 1}) in Row {r + 1}.",
                        "matrix": _frac_mat_to_float(M),
                        "matrix_str": _frac_mat_to_str(M),
                        "latex": format_rational_matrix_latex(M, aug_col=aug_col),
                        "flops": op_flops,
                    }
                )

    pivot_cols = [c for _, c in pivot_positions]
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(pivot_col_limit) if c not in pivot_set]

    return {
        "rref": _copy_frac_mat(M),
        "rref_str": _frac_mat_to_str(M),
        "rref_float": _frac_mat_to_float(M),
        "rref_latex": format_rational_matrix_latex(M, aug_col=aug_col),
        "pivot_positions": pivot_positions,
        "pivot_cols": pivot_cols,
        "free_cols": free_cols,
        "steps": steps,
        "total_flops": total_flops,
    }


def inverse_rational(
    matrix: np.ndarray | list[list[Any]],
    max_dim: int = 8,
    pivoting: PivotingMode = "partial",
) -> dict[str, Any]:
    """Compute exact A^-1 in Q using fractions.Fraction via [A | I] ~ [I | A^-1]."""
    rows_raw = matrix.tolist() if isinstance(matrix, np.ndarray) else list(matrix)
    n = len(rows_raw)
    if n == 0 or any(len(r) != n for r in rows_raw):
        raise ValueError("Only square matrices can be inverted.")
    if n > max_dim:
        raise ValueError(
            f"Exact rational inversion is capped at {max_dim}×{max_dim}; received {n}×{n}."
        )

    aug: list[list[Fraction]] = []
    for r in range(n):
        left = [_to_fraction(v) for v in rows_raw[r]]
        right = [Fraction(1, 1) if c == r else Fraction(0, 1) for c in range(n)]
        aug.append(left + right)

    res = rref_rational_with_trace(
        aug, max_dim=max_dim, max_pivot_col=n, pivoting=pivoting, aug_col=n
    )
    rref_mat: list[list[Fraction]] = res["rref"]
    is_inv = len(res["pivot_cols"]) == n and all(
        rref_mat[r][c] == (Fraction(1, 1) if r == c else Fraction(0, 1))
        for r in range(n)
        for c in range(n)
    )

    if is_inv:
        inv_frac = [rref_mat[r][n:] for r in range(n)]
        return {
            "is_invertible": True,
            "inverse": inv_frac,
            "inverse_str": _frac_mat_to_str(inv_frac),
            "inverse_float": _frac_mat_to_float(inv_frac),
            "inverse_latex": format_rational_matrix_latex(inv_frac),
            "steps": res["steps"],
            "total_flops": res["total_flops"],
            "reason": (
                f"Exact rational reduction found {n} pivots (full rank {n}), so [M | I] ~ [I | M⁻¹] "
                "with zero roundoff error."
            ),
        }

    return {
        "is_invertible": False,
        "inverse": None,
        "inverse_str": None,
        "inverse_float": None,
        "inverse_latex": None,
        "steps": res["steps"],
        "total_flops": res["total_flops"],
        "reason": (
            f"Exact rational reduction found only {len(res['pivot_cols'])} pivot(s) out of {n}; "
            "matrix is singular."
        ),
    }


def solve_linear_system_rational(
    A: np.ndarray | list[list[Any]],
    b: np.ndarray | list[Any],
    max_dim: int = 8,
) -> dict[str, Any]:
    """Solve Ax = b exactly in Q using fractions.Fraction (zero roundoff)."""
    rows_raw = A.tolist() if isinstance(A, np.ndarray) else list(A)
    b_raw = b.tolist() if isinstance(b, np.ndarray) else list(b)
    m = len(rows_raw)
    if m == 0:
        raise ValueError("Matrix A must be non-empty.")
    n = len(rows_raw[0])
    if len(b_raw) != m:
        raise ValueError(f"Dimension mismatch: A has {m} rows, b has {len(b_raw)}.")
    if m > max_dim or n > max_dim:
        raise ValueError(f"Exact rational solve capped at {max_dim}×{max_dim}; received {m}×{n}.")

    aug = [
        [_to_fraction(v) for v in rows_raw[r]] + [_to_fraction(b_raw[r])]
        for r in range(m)
    ]
    res = rref_rational_with_trace(aug, max_dim=max_dim, max_pivot_col=n, aug_col=n)
    rref_mat: list[list[Fraction]] = res["rref"]
    rank = len(res["pivot_positions"])
    inconsistent = any(rref_mat[r][n] != 0 for r in range(rank, m))

    if inconsistent:
        return {
            "is_consistent": False,
            "solution_type": "inconsistent",
            "particular": None,
            "particular_str": None,
            "particular_float": None,
            "parametric_latex": r"\text{No exact solution in } \mathbb{Q}^n",
            "steps": res["steps"],
            "total_flops": res["total_flops"],
        }

    particular = [Fraction(0, 1) for _ in range(n)]
    for p_row, p_col in res["pivot_positions"]:
        particular[p_col] = rref_mat[p_row][n]

    sol_type = "unique" if len(res["free_cols"]) == 0 else "infinite"
    vec_body = r" \\ ".join(format_fraction_latex(v) for v in particular)
    latex = rf"\mathbf{{x}}_{{\mathbb{{Q}}}} = \begin{{bmatrix}} {vec_body} \end{{bmatrix}}"

    return {
        "is_consistent": True,
        "solution_type": sol_type,
        "particular": particular,
        "particular_str": [format_fraction_str(v) for v in particular],
        "particular_float": [float(v) for v in particular],
        "parametric_latex": latex,
        "steps": res["steps"],
        "total_flops": res["total_flops"],
    }
