"""Comprehensive pytest suite for the 2D/3D Linear Algebra Graphics Engine.

Note on Academic Constraints:
    Cross-validation against ``numpy.linalg`` is strictly confined to this test
    suite. This suite also enforces programmatically that zero calls to
    ``np.linalg`` or ``scipy.linalg`` exist in ``src/`` or ``app.py``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.la_core import (
    analyze_matrix,
    column_space_basis,
    linear_independence_check,
    matrix_inverse,
    matrix_rank,
    null_space_basis,
    partition_homogeneous_matrix,
    rref_with_steps,
    solve_linear_system,
    span_check,
)
from src.shapes import (
    from_homogeneous,
    get_builtin_shapes,
    parse_custom_polygon,
    to_homogeneous,
)
from src.transforms import (
    TransformStep,
    apply_perspective_projection,
    apply_transform,
    commutator_check,
    compose_reversed,
    compose_transforms,
    perspective_projection_matrix,
    projection_2d,
    projection_3d,
    reflection_2d,
    rotation_2d,
    rotation_3d_x,
    rotation_3d_y,
    rotation_3d_z,
    scaling_2d,
    shear_2d,
    transform_about_point,
    translation_2d,
    translation_3d,
    verify_inverse_undo,
)


# ---------------------------------------------------------------------------
# 1. Academic Scope Guardrail Enforcement
# ---------------------------------------------------------------------------


def test_no_forbidden_linalg_imports_in_core_or_app() -> None:
    """Verify src/ and app.py contain zero calls/imports of np.linalg or scipy.linalg."""
    import ast

    files_to_check = [
        PROJECT_ROOT / "src" / "la_core.py",
        PROJECT_ROOT / "src" / "transforms.py",
        PROJECT_ROOT / "src" / "shapes.py",
        PROJECT_ROOT / "app.py",
    ]
    for fpath in files_to_check:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "linalg" in alias.name:
                        pytest.fail(f"Forbidden import {alias.name!r} in {fpath.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "linalg" in mod or any("linalg" in a.name for a in node.names):
                    pytest.fail(f"Forbidden import from {mod!r} in {fpath.name}:{node.lineno}")
            elif isinstance(node, ast.Attribute) and node.attr == "linalg":
                pytest.fail(f"Forbidden .linalg attribute access in {fpath.name}:{node.lineno}")


# ---------------------------------------------------------------------------
# 2. RREF, Partial Pivoting, and Rank Validation (Sec 1.1-1.2, 2.9)
# ---------------------------------------------------------------------------


def _assert_valid_rref(R: np.ndarray, pivot_positions: list[tuple[int, int]], tol: float = 1e-8) -> None:
    """Assert matrix R satisfies all four RREF axioms from Lay Sec 1.2."""
    m, n = R.shape
    prev_col = -1
    for idx, (pr, pc) in enumerate(pivot_positions):
        assert pr == idx, "Pivot rows must be consecutive from top."
        assert pc > prev_col, "Each leading entry must be strictly right of the one above."
        prev_col = pc
        assert abs(R[pr, pc] - 1.0) < tol, "Leading entry in RREF must be 1."
        # All other entries in pivot column must be 0
        for r in range(m):
            if r != pr:
                assert abs(R[r, pc]) < tol, f"Nonzero entry above/below pivot at ({r}, {pc})."
        # All entries left of pivot in its row must be 0
        for c in range(pc):
            assert abs(R[pr, c]) < tol

    # All rows below the last pivot must be zero rows
    for r in range(len(pivot_positions), m):
        assert np.all(np.abs(R[r, :]) < tol), f"Row {r} below pivots should be all zero."


def test_rref_edge_cases() -> None:
    # Zero matrix
    Z = np.zeros((3, 4))
    res_z = rref_with_steps(Z)
    assert res_z.pivot_cols == []
    assert res_z.free_cols == [0, 1, 2, 3]
    assert np.allclose(res_z.rref, Z)

    # Identity matrix (requires 0 elementary operations)
    I4 = np.eye(4)
    res_i = rref_with_steps(I4)
    assert res_i.pivot_cols == [0, 1, 2, 3]
    assert len(res_i.steps) == 1  # Initial snapshot only
    _assert_valid_rref(res_i.rref, res_i.pivot_positions)

    # Partial pivoting stability test: tiny top-left entry
    A_pivot = np.array([[1e-14, 1.0, 2.0], [1.0, 1.0, 3.0]], dtype=np.float64)
    res_p = rref_with_steps(A_pivot)
    _assert_valid_rref(res_p.rref, res_p.pivot_positions)
    assert any(step.operation_type == "Interchange" for step in res_p.steps)
    expected = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
    assert np.allclose(res_p.rref, expected, atol=1e-9)


def test_rank_matches_numpy_across_random_and_singular_matrices() -> None:
    rng = np.random.default_rng(42)
    test_matrices = [
        np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]], dtype=float),  # rank 1
        np.array([[1, 2, 3], [2, 4, 6], [1, 1, 2]], dtype=float),  # rank 2
        np.array([[1, 0, 2, -1], [0, 1, -3, 2], [2, -1, 7, -4]], dtype=float),  # rank 2
        np.zeros((4, 3)),  # rank 0
    ]
    # Add random full-rank and explicitly constructed rank-deficient matrices
    for m, n, target_r in [(3, 3, 2), (4, 4, 2), (4, 5, 3), (5, 3, 2), (5, 5, 5), (3, 5, 3)]:
        U = rng.integers(-4, 5, size=(m, target_r)).astype(float)
        V = rng.integers(-4, 5, size=(target_r, n)).astype(float)
        test_matrices.append(U @ V)

    for A in test_matrices:
        res = rref_with_steps(A)
        _assert_valid_rref(res.rref, res.pivot_positions)
        assert matrix_rank(A) == int(np.linalg.matrix_rank(A))


# ---------------------------------------------------------------------------
# 3. Linear Systems Ax = b & Parametric Vector Form (Sec 1.3-1.5)
# ---------------------------------------------------------------------------


def test_solve_linear_system_unique_matches_numpy() -> None:
    rng = np.random.default_rng(7)
    for n in (2, 3, 4, 5):
        A = rng.normal(size=(n, n)) + 3.0 * np.eye(n)
        b = rng.normal(size=n)
        sol = solve_linear_system(A, b)
        np_x = np.linalg.solve(A, b)
        assert sol.is_consistent is True
        assert sol.solution_type == "unique"
        assert sol.particular is not None
        assert np.allclose(sol.particular, np_x, atol=1e-8)
        assert sol.homogeneous_basis == []


def test_solve_linear_system_infinite_and_inconsistent() -> None:
    # Infinite solutions: rank 2, 3 unknowns
    A = np.array([[1, 2, -1], [2, 4, -2], [0, 1, 3]], dtype=float)
    b = np.array([3, 6, 4], dtype=float)
    sol = solve_linear_system(A, b)
    assert sol.is_consistent is True
    assert sol.solution_type == "infinite"
    assert sol.particular is not None
    assert len(sol.homogeneous_basis) == 1
    assert np.allclose(A @ sol.particular, b, atol=1e-9)
    # Any scalar multiple of the null vector added to particular solves Ax = b
    for t in (-5.0, 2.5, 17.0):
        x_gen = sol.particular + t * sol.homogeneous_basis[0]
        assert np.allclose(A @ x_gen, b, atol=1e-9)

    # Inconsistent system
    b_bad = np.array([3, 7, 4], dtype=float)
    sol_bad = solve_linear_system(A, b_bad)
    assert sol_bad.is_consistent is False
    assert sol_bad.solution_type == "inconsistent"
    assert sol_bad.particular is None
    assert span_check(A, b_bad)["in_span"] is False


# ---------------------------------------------------------------------------
# 4. Matrix Inverse via [A | I] ~ [I | A^-1] (Sec 2.2)
# ---------------------------------------------------------------------------


def test_matrix_inverse_matches_numpy() -> None:
    rng = np.random.default_rng(123)
    invertible_cases = [
        rotation_2d(37.0),
        shear_2d(0.75, -0.25) @ translation_2d(3.0, -2.0),
        rotation_3d_x(25.0) @ rotation_3d_y(-40.0) @ translation_3d(1.5, -2.0, 4.0),
        rng.normal(size=(4, 4)) + 4.0 * np.eye(4),
        rng.normal(size=(5, 5)) + 5.0 * np.eye(5),
    ]
    for M in invertible_cases:
        inv_res = matrix_inverse(M)
        assert inv_res.is_invertible is True
        assert inv_res.inverse is not None
        expected = np.linalg.inv(M)
        assert np.allclose(inv_res.inverse, expected, atol=1e-8)
        assert np.allclose(M @ inv_res.inverse, np.eye(M.shape[0]), atol=1e-8)
        assert np.allclose(inv_res.inverse @ M, np.eye(M.shape[0]), atol=1e-8)


def test_matrix_inverse_singular_and_nonsquare() -> None:
    for S in [projection_2d("line_angle", 40.0), projection_3d("xy_plane"), np.zeros((3, 3))]:
        inv_res = matrix_inverse(S)
        assert inv_res.is_invertible is False
        assert inv_res.inverse is None

    with pytest.raises(ValueError):
        matrix_inverse(np.ones((2, 3)))


# ---------------------------------------------------------------------------
# 5. Subspaces (Col A, Nul A), Rank Theorem, Independence & IMT (Sec 1.7, 2.3, 2.8-2.9)
# ---------------------------------------------------------------------------


def test_subspaces_rank_theorem_and_imt() -> None:
    # Classic Lay Sec 2.8-2.9 style matrix: 3x4 with rank 2
    A = np.array(
        [
            [1, 3, -2, 5],
            [2, 6, -4, 10],
            [1, 3, 1, 2],
        ],
        dtype=float,
    )
    diag = analyze_matrix(A)
    assert diag.rank == 2
    assert diag.nullity == 2
    assert diag.rank_theorem_holds is True
    assert diag.rank + diag.nullity == A.shape[1]
    assert diag.is_one_to_one is False
    assert diag.is_onto is False
    assert diag.is_square is False

    # Col A basis must consist of literal pivot columns of ORIGINAL A
    assert len(diag.col_basis) == 2
    assert np.allclose(diag.col_basis[0], A[:, 0])
    assert np.allclose(diag.col_basis[1], A[:, 2])

    # Every Nul A basis vector satisfies A v = 0 and they are linearly independent
    assert len(diag.nul_basis) == 2
    for v in diag.nul_basis:
        assert np.allclose(A @ v, np.zeros(3), atol=1e-9)
    nul_mat = np.column_stack(diag.nul_basis)
    assert int(np.linalg.matrix_rank(nul_mat)) == 2

    # Linear independence check
    indep = linear_independence_check(A)
    assert indep["is_independent"] is False
    assert indep["dependence_relation"] is not None

    # Square invertible vs. singular IMT consistency
    A_inv = np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=float)
    d_inv = analyze_matrix(A_inv)
    assert d_inv.is_invertible is True
    assert all(item["status"] is True for item in d_inv.imt_checklist)

    A_sing = projection_3d("xy_plane")[:3, :3]
    d_sing = analyze_matrix(A_sing)
    assert d_sing.is_invertible is False
    assert all(item["status"] is False for item in d_sing.imt_checklist)


# ---------------------------------------------------------------------------
# 6. Homogeneous Transforms, Partitioned Blocks, Non-Commutativity & Perspective (Sec 2.1, 2.4, 2.7)
# ---------------------------------------------------------------------------


def test_partitioned_block_matrix_and_composition_order() -> None:
    steps = [
        TransformStep("rot", "Rotate 90", rotation_2d(90.0), 2),
        TransformStep("trans", "Translate (3, 1)", translation_2d(3.0, 1.0), 2),
    ]
    M = compose_transforms(steps, 2)
    blocks = partition_homogeneous_matrix(M)
    assert blocks["is_affine"] is True
    assert np.allclose(blocks["A"], rotation_2d(90.0)[:2, :2])
    assert np.allclose(blocks["b"], np.array([3.0, 1.0]))

    # Point (1, 0) rotated 90° -> (0, 1), then translated (3, 1) -> (3, 2)
    pt = to_homogeneous(np.array([[1.0], [0.0]]))
    out = from_homogeneous(apply_transform(M, pt))
    assert np.allclose(out, np.array([[3.0], [2.0]]), atol=1e-9)

    # Reversed order: translate (1, 0) -> (4, 1), then rotate 90° -> (-1, 4)
    M_rev = compose_reversed(steps, 2)
    out_rev = from_homogeneous(apply_transform(M_rev, pt))
    assert np.allclose(out_rev, np.array([[-1.0], [4.0]]), atol=1e-9)
    assert not commutator_check(steps[0].matrix, steps[1].matrix)["commutes"]


def test_3d_rotations_non_commutative() -> None:
    Rx = rotation_3d_x(90.0)
    Ry = rotation_3d_y(90.0)
    res = commutator_check(Rx, Ry)
    assert res["commutes"] is False
    assert res["max_diff"] > 0.5


def test_transform_about_fixed_point() -> None:
    # Rotating (2, 1) by 180° about fixed center (1, 1) should map it to (0, 1)
    M = transform_about_point(rotation_2d(180.0), [1.0, 1.0])
    pt = to_homogeneous(np.array([[2.0], [1.0]]))
    res = from_homogeneous(apply_transform(M, pt))
    assert np.allclose(res, np.array([[0.0], [1.0]]), atol=1e-9)


def test_verify_inverse_undo_and_shoes_and_socks() -> None:
    shape = get_builtin_shapes(2)["Lay's Letter N (Sec 2.7)"]
    steps = [
        TransformStep("shear", "Shear", shear_2d(0.4, 0.0), 2),
        TransformStep("rot", "Rotate", rotation_2d(30.0), 2),
        TransformStep("scale", "Scale", scaling_2d(1.2, 0.8), 2),
        TransformStep("trans", "Translate", translation_2d(2.0, -1.5), 2),
    ]
    M = compose_transforms(steps, 2)
    undo = verify_inverse_undo(M, shape.vertices, steps=steps)
    assert undo["is_invertible"] is True
    assert undo["max_reconstruction_error"] < 1e-9
    assert undo["product_check_error"] < 1e-9
    assert undo["shoes_and_socks_verified"] is True

    # Singular projection cannot be undone
    M_sing = projection_2d("x_axis")
    undo_sing = verify_inverse_undo(M_sing, shape.vertices)
    assert undo_sing["is_invertible"] is False
    assert undo_sing["D_restored"] is None


def test_lay_sec_2_7_perspective_projection_exact() -> None:
    """Validate exact Lay 5th Ed. Sec 2.7 Example 6 perspective projection."""
    # Viewer at (0, 0, 10), point (3, 2, -5) -> x* = 3/(1 - (-5)/10) = 2, y* = 2/1.5 = 4/3
    d = 10.0
    P = perspective_projection_matrix(d)
    assert np.allclose(P[3, :], [0.0, 0.0, -0.1, 1.0])

    D = to_homogeneous(np.array([[3.0, 0.0], [2.0, 4.0], [-5.0, 0.0]]))
    res = apply_perspective_projection(D, d)
    assert res["all_valid"] is True
    assert np.allclose(res["projected_2d"][:, 0], [2.0, 4.0 / 3.0], atol=1e-9)
    # Point already on z = 0 plane maps to itself
    assert np.allclose(res["projected_2d"][:, 1], [0.0, 4.0], atol=1e-9)

    # Vertex at or behind viewer z >= d triggers invalid flag
    D_behind = to_homogeneous(np.array([[1.0, 1.0], [1.0, 1.0], [10.0, 12.0]]))
    res_behind = apply_perspective_projection(D_behind, d)
    assert res_behind["all_valid"] is False
    assert res_behind["invalid_vertex_indices"] == [0, 1]

    with pytest.raises(ValueError):
        perspective_projection_matrix(0.0)


# ---------------------------------------------------------------------------
# 7. Shapes & Custom Polygon Parser Validation
# ---------------------------------------------------------------------------


def test_builtin_shapes_and_custom_polygon_parser() -> None:
    for dim in (2, 3):
        shapes = get_builtin_shapes(dim)
        assert len(shapes) >= 4
        for s in shapes.values():
            assert s.vertices.shape[0] == dim + 1
            assert np.allclose(s.vertices[-1, :], 1.0)
            n_v = s.vertices.shape[1]
            for u, v in s.edges:
                assert 0 <= u < n_v and 0 <= v < n_v

    poly = parse_custom_polygon("(0, 0); (2, 0)\n(2, 1); (0, 1)", closed=True)
    assert poly.vertices.shape == (3, 4)
    assert len(poly.edges) == 4

    with pytest.raises(ValueError):
        parse_custom_polygon("only_one_point")
    with pytest.raises(ValueError):
        parse_custom_polygon("1, 2")  # fewer than 2 vertices
