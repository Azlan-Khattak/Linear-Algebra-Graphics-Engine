"""Property-based fuzzing tests using Hypothesis for Lay Chapters 1-2 invariants.

Cross-validation against ``numpy.linalg`` is strictly confined to ``backend/tests/``.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.la_core import (
    analyze_matrix,
    decompose_to_elementary_matrices,
    inverse_rational,
    lu_factorization,
    matrix_inverse,
    rref_rational_with_trace,
    rref_with_steps,
    solve_via_lu,
)


@st.composite
def int_matrix(
    draw: st.DrawFn,
    min_rows: int = 2,
    max_rows: int = 4,
    min_cols: int = 2,
    max_cols: int = 5,
    min_val: int = -5,
    max_val: int = 5,
) -> np.ndarray:
    m = draw(st.integers(min_value=min_rows, max_value=max_rows))
    n = draw(st.integers(min_value=min_cols, max_value=max_cols))
    rows = draw(
        st.lists(
            st.lists(st.integers(min_value=min_val, max_value=max_val), min_size=n, max_size=n),
            min_size=m,
            max_size=m,
        )
    )
    return np.array(rows, dtype=np.float64)


@st.composite
def invertible_int_matrix(
    draw: st.DrawFn,
    min_n: int = 2,
    max_n: int = 4,
) -> np.ndarray:
    """Generate a guaranteed diagonally dominant (invertible) n x n matrix."""
    n = draw(st.integers(min_value=min_n, max_value=max_n))
    rows = draw(
        st.lists(
            st.lists(st.integers(min_value=-3, max_value=3), min_size=n, max_size=n),
            min_size=n,
            max_size=n,
        )
    )
    A = np.array(rows, dtype=np.float64)
    for i in range(n):
        row_sum = float(np.sum(np.abs(A[i, :]))) - abs(float(A[i, i]))
        sign = 1.0 if A[i, i] >= 0 else -1.0
        A[i, i] = sign * (row_sum + float(draw(st.integers(min_value=1, max_value=4))))
    return A


@settings(max_examples=80, deadline=None)
@given(A=int_matrix())
def test_property_rref_idempotence(A: np.ndarray) -> None:
    """RREF is idempotent: rref(rref(A)) == rref(A)."""
    r1 = rref_with_steps(A, record_steps=False).rref
    r2 = rref_with_steps(r1, record_steps=False).rref
    assert np.allclose(r1, r2, atol=1e-9)


@settings(max_examples=80, deadline=None)
@given(
    A=int_matrix(),
    scale=st.sampled_from([-3.0, -2.0, 2.0, 3.0, 0.5]),
    add_factor=st.integers(min_value=-4, max_value=4),
)
def test_property_row_equivalence_invariance(
    A: np.ndarray,
    scale: float,
    add_factor: int,
) -> None:
    """Applying valid elementary row operations never changes RREF(A)."""
    base_rref = rref_with_steps(A, record_steps=False).rref
    B = A.copy()
    # 1. Interchange rows 0 and -1
    B[[0, -1], :] = B[[-1, 0], :]
    # 2. Scale row 0 by nonzero scalar
    B[0, :] = B[0, :] * scale
    # 3. Replacement: row 1 <- row 1 + add_factor * row 0
    B[1, :] = B[1, :] + float(add_factor) * B[0, :]
    transformed_rref = rref_with_steps(B, record_steps=False).rref
    assert np.allclose(base_rref, transformed_rref, atol=1e-8)


@settings(max_examples=80, deadline=None)
@given(A=int_matrix())
def test_property_rank_nullity_and_nullspace_annihilation(A: np.ndarray) -> None:
    """Rank Theorem: rank(A) + dim(Nul A) = n, and A v = 0 for all v in Nul(A) basis."""
    diag = analyze_matrix(A, record_steps=False)
    n = A.shape[1]
    assert diag.rank + diag.nullity == n
    assert diag.rank == int(np.linalg.matrix_rank(A))
    for v in diag.nul_basis:
        assert float(np.max(np.abs(A @ v))) < 1e-8


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_property_shoes_and_socks_inverse_law(data: st.DataObject) -> None:
    """For invertible n x n matrices A and B, (AB)^-1 == B^-1 A^-1."""
    n = data.draw(st.integers(min_value=2, max_value=4))
    A = data.draw(invertible_int_matrix(min_n=n, max_n=n))
    B = data.draw(invertible_int_matrix(min_n=n, max_n=n))
    inv_AB = matrix_inverse(A @ B, record_steps=False)
    inv_A = matrix_inverse(A, record_steps=False)
    inv_B = matrix_inverse(B, record_steps=False)
    assert inv_AB.is_invertible and inv_AB.inverse is not None
    assert inv_A.is_invertible and inv_A.inverse is not None
    assert inv_B.is_invertible and inv_B.inverse is not None
    assert np.allclose(inv_AB.inverse, inv_B.inverse @ inv_A.inverse, atol=1e-7)


@settings(max_examples=80, deadline=None)
@given(A=invertible_int_matrix(), data=st.data())
def test_property_pa_equals_lu_and_triangular_solve(
    A: np.ndarray,
    data: st.DataObject,
) -> None:
    """PA = LU exact structure, reconstruction < 1e-9, and solve_via_lu matches np.linalg.solve."""
    n = A.shape[0]
    b = np.array(
        data.draw(st.lists(st.integers(min_value=-10, max_value=10), min_size=n, max_size=n)),
        dtype=np.float64,
    )
    lu = lu_factorization(A, pivoting=True)
    assert lu.is_singular is False
    assert lu.reconstruction_error < 1e-9
    assert float(np.max(np.abs((lu.P @ A) - (lu.L @ lu.U)))) < 1e-9

    # L must be unit lower-triangular; U must be upper-triangular
    assert np.allclose(np.diag(lu.L), np.ones(n), atol=1e-12)
    assert np.allclose(np.triu(lu.L, k=1), 0.0, atol=1e-12)
    assert np.allclose(np.tril(lu.U, k=-1), 0.0, atol=1e-12)

    sol = solve_via_lu(lu.P, lu.L, lu.U, b)
    assert sol.is_singular is False and sol.x is not None
    expected_x = np.linalg.solve(A, b)
    assert np.allclose(sol.x, expected_x, atol=1e-8)


@settings(max_examples=70, deadline=None)
@given(A=invertible_int_matrix(min_n=2, max_n=4))
def test_property_elementary_decomposition_reconstruction(A: np.ndarray) -> None:
    """For invertible A, ||A - E_1^-1 ... E_k^-1||_inf < 1e-9."""
    res = decompose_to_elementary_matrices(A)
    assert res["is_invertible"] is True
    assert res["reconstruction_error"] is not None
    assert res["reconstruction_error"] < 1e-9


@settings(max_examples=60, deadline=None)
@given(A=invertible_int_matrix(min_n=2, max_n=4))
def test_property_exact_rational_rref_and_inverse(A: np.ndarray) -> None:
    """Exact rational RREF & inverse obey A * A^-1 == I with zero roundoff in Q."""
    rat_rref = rref_rational_with_trace(A, max_dim=8)
    n = A.shape[0]
    for r in range(n):
        for c in range(n):
            expected = Fraction(1, 1) if r == c else Fraction(0, 1)
            assert rat_rref["rref"][r][c] == expected

    rat_inv = inverse_rational(A, max_dim=8)
    assert rat_inv["is_invertible"] is True
    inv_f = rat_inv["inverse"]
    assert inv_f is not None
    A_frac = [[Fraction(round(float(A[r, c])), 1) for c in range(n)] for r in range(n)]
    for r in range(n):
        for c in range(n):
            entry = sum(A_frac[r][k] * inv_f[k][c] for k in range(n))
            assert entry == (Fraction(1, 1) if r == c else Fraction(0, 1))
