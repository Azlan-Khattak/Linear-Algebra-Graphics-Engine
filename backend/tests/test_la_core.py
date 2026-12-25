"""Comprehensive pytest suite for the from-scratch Lay Ch. 1-2 math engine.

Note on Academic Constraints:
    Cross-validation against ``numpy.linalg`` is strictly confined to
    ``backend/tests/``. This suite programmatically verifies via AST inspection
    that zero calls or imports of ``np.linalg`` or ``scipy.linalg`` exist
    anywhere inside ``backend/app/``.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.la_core import (
    analyze_matrix,
    compare_pivoting_precision,
    linear_independence_check,
    matrix_inverse,
    matrix_rank,
    partition_homogeneous_matrix,
    rref_with_steps,
    solve_linear_system,
    span_check,
)
from app.shapes import (
    from_homogeneous,
    get_builtin_shapes,
    parse_custom_polygon,
    parse_obj_mesh,
    parse_svg_path,
    to_homogeneous,
)
from app.transforms import (
    TransformStep,
    apply_perspective_projection,
    apply_transform,
    commutator_check,
    compose_reversed,
    compose_transforms,
    perspective_projection_matrix,
    projection_2d,
    projection_3d,
    rotation_2d,
    rotation_3d_x,
    rotation_3d_y,
    shear_2d,
    transform_about_point,
    translation_2d,
    translation_3d,
    validate_challenge,
    verify_inverse_undo,
)


def test_no_forbidden_linalg_imports_in_backend_app() -> None:
    """Verify every Python file in backend/app/ contains zero .linalg imports/calls."""
    app_dir = BACKEND_ROOT / "app"
    py_files = sorted(app_dir.glob("*.py"))
    assert len(py_files) >= 5
    for fpath in py_files:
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


def _assert_valid_rref(
    R: np.ndarray,
    pivot_positions: list[tuple[int, int]],
    tol: float = 1e-8,
) -> None:
    """Assert matrix R satisfies all four RREF axioms from Lay Sec 1.2."""
    m, _ = R.shape
    prev_col = -1
    for idx, (pr, pc) in enumerate(pivot_positions):
        assert pr == idx
        assert pc > prev_col
        prev_col = pc
        assert abs(R[pr, pc] - 1.0) < tol
        for r in range(m):
            if r != pr:
                assert abs(R[r, pc]) < tol
        for c in range(pc):
            assert abs(R[pr, c]) < tol
    for r in range(len(pivot_positions), m):
        assert np.all(np.abs(R[r, :]) < tol)


def test_rref_edge_cases_and_flop_counts() -> None:
    Z = np.zeros((3, 4))
    res_z = rref_with_steps(Z)
    assert res_z.pivot_cols == []
    assert res_z.free_cols == [0, 1, 2, 3]
    assert res_z.total_flops == 0

    I4 = np.eye(4)
    res_i = rref_with_steps(I4)
    assert res_i.pivot_cols == [0, 1, 2, 3]
    assert len(res_i.steps) == 1
    assert res_i.total_flops == 0
    _assert_valid_rref(res_i.rref, res_i.pivot_positions)

    A_pivot = np.array([[1e-14, 1.0, 2.0], [1.0, 1.0, 3.0]], dtype=np.float64)
    res_p = rref_with_steps(A_pivot, pivoting="partial")
    _assert_valid_rref(res_p.rref, res_p.pivot_positions)
    assert any(step.operation_type == "Interchange" for step in res_p.steps)
    assert res_p.total_flops > 0
    assert res_p.total_flops == sum(s.flops for s in res_p.steps)
    expected = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
    assert np.allclose(res_p.rref, expected, atol=1e-9)


def test_naive_vs_partial_pivoting_precision() -> None:
    """Lay Sec 1.2 Numerical Note: partial pivoting prevents tiny-pivot cancellation."""
    eps = 1e-14
    A = np.array([[eps, 1.0], [1.0, 1.0]], dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)

    comp = compare_pivoting_precision(A, b, tol=1e-18)
    assert comp["partial"]["is_consistent"] is True
    assert comp["naive"]["is_consistent"] is True
    assert comp["partial"]["interchanges"] >= 1
    assert comp["naive"]["interchanges"] == 0
    assert comp["partial"]["residual_inf"] is not None
    assert comp["naive"]["residual_inf"] is not None
    # Partial pivoting should achieve near machine-epsilon accuracy while naive degrades severely
    assert comp["partial"]["residual_inf"] < 1e-14
    assert comp["naive"]["residual_inf"] > comp["partial"]["residual_inf"] * 1e6
    assert comp["partial"]["total_flops"] > 0
    assert comp["naive"]["total_flops"] > 0


def test_rank_matches_numpy_across_random_and_singular_matrices() -> None:
    rng = np.random.default_rng(42)
    test_matrices = [
        np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]], dtype=float),
        np.array([[1, 2, 3], [2, 4, 6], [1, 1, 2]], dtype=float),
        np.array([[1, 0, 2, -1], [0, 1, -3, 2], [2, -1, 7, -4]], dtype=float),
        np.zeros((4, 3)),
    ]
    for m, n, target_r in [(3, 3, 2), (4, 4, 2), (4, 5, 3), (5, 3, 2), (5, 5, 5), (3, 5, 3)]:
        U = rng.integers(-4, 5, size=(m, target_r)).astype(float)
        V = rng.integers(-4, 5, size=(target_r, n)).astype(float)
        test_matrices.append(U @ V)

    for A in test_matrices:
        res = rref_with_steps(A)
        _assert_valid_rref(res.rref, res.pivot_positions)
        assert matrix_rank(A) == int(np.linalg.matrix_rank(A))


def test_solve_linear_system_unique_infinite_and_inconsistent() -> None:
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

    A_inf = np.array([[1, 2, -1], [2, 4, -2], [0, 1, 3]], dtype=float)
    b_inf = np.array([3, 6, 4], dtype=float)
    sol_inf = solve_linear_system(A_inf, b_inf)
    assert sol_inf.is_consistent is True
    assert sol_inf.solution_type == "infinite"
    assert sol_inf.particular is not None
    assert len(sol_inf.homogeneous_basis) == 1
    assert np.allclose(A_inf @ (sol_inf.particular + 3.5 * sol_inf.homogeneous_basis[0]), b_inf, atol=1e-9)

    b_bad = np.array([3, 7, 4], dtype=float)
    assert solve_linear_system(A_inf, b_bad).is_consistent is False
    assert span_check(A_inf, b_bad)["in_span"] is False


def test_matrix_inverse_matches_numpy_and_tracks_flops() -> None:
    rng = np.random.default_rng(123)
    invertible_cases = [
        rotation_2d(37.0),
        shear_2d(0.75, -0.25) @ translation_2d(3.0, -2.0),
        rotation_3d_x(25.0) @ rotation_3d_y(-40.0) @ translation_3d(1.5, -2.0, 4.0),
        rng.normal(size=(4, 4)) + 4.0 * np.eye(4),
    ]
    for M in invertible_cases:
        inv_res = matrix_inverse(M)
        assert inv_res.is_invertible is True
        assert inv_res.inverse is not None
        assert inv_res.total_flops > 0
        assert np.allclose(inv_res.inverse, np.linalg.inv(M), atol=1e-8)

    for S in [projection_2d("line_angle", 40.0), projection_3d("xy_plane"), np.zeros((3, 3))]:
        inv_res = matrix_inverse(S)
        assert inv_res.is_invertible is False
        assert inv_res.inverse is None

    with pytest.raises(ValueError):
        matrix_inverse(np.ones((2, 3)))


def test_subspaces_rank_theorem_and_imt() -> None:
    A = np.array([[1, 3, -2, 5], [2, 6, -4, 10], [1, 3, 1, 2]], dtype=float)
    diag = analyze_matrix(A)
    assert diag.rank == 2
    assert diag.nullity == 2
    assert diag.rank_theorem_holds is True
    assert np.allclose(diag.col_basis[0], A[:, 0])
    assert np.allclose(diag.col_basis[1], A[:, 2])
    for v in diag.nul_basis:
        assert np.allclose(A @ v, np.zeros(3), atol=1e-9)
    assert linear_independence_check(A)["is_independent"] is False

    d_inv = analyze_matrix(np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=float))
    assert all(item["status"] is True for item in d_inv.imt_checklist)
    d_sing = analyze_matrix(projection_3d("xy_plane")[:3, :3])
    assert all(item["status"] is False for item in d_sing.imt_checklist)


def test_transforms_perspective_and_challenges() -> None:
    steps = [
        TransformStep("rot", "Rotate 90", rotation_2d(90.0), 2),
        TransformStep("trans", "Translate (3, 0)", translation_2d(3.0, 0.0), 2),
    ]
    M = compose_transforms(steps, 2)
    M_rev = compose_reversed(steps, 2)
    assert not np.allclose(M, M_rev)
    assert not commutator_check(steps[0].matrix, steps[1].matrix)["commutes"]

    blocks = partition_homogeneous_matrix(M)
    assert blocks["is_affine"] is True

    # Fixed point rotation challenge check
    fp_steps = [
        TransformStep("translate", "T(-2,-1)", translation_2d(-2.0, -1.0), 2),
        TransformStep("rotate", "R(90)", rotation_2d(90.0), 2),
        TransformStep("translate", "T(2,1)", translation_2d(2.0, 1.0), 2),
    ]
    assert validate_challenge("fixed_point_rotation", 2, fp_steps)["passed"] is True
    assert validate_challenge("non_commutative_target", 2, steps)["passed"] is True
    assert validate_challenge("rank_one_collapse", 2, [TransformStep("project", "P", projection_2d("x_axis"), 2)])["passed"] is True
    assert validate_challenge("flatten_3d_plane", 3, [TransformStep("project", "P", projection_3d("xy_plane"), 3)])["passed"] is True

    # Fixed point helper + inverse undo
    M_fp = transform_about_point(rotation_2d(180.0), [1.0, 1.0])
    out = from_homogeneous(apply_transform(M_fp, to_homogeneous(np.array([[2.0], [1.0]]))))
    assert np.allclose(out, np.array([[0.0], [1.0]]), atol=1e-9)

    shape = get_builtin_shapes(2)["Lay's Letter N (Sec 2.7)"]
    undo = verify_inverse_undo(M, shape.vertices, steps=steps)
    assert undo["is_invertible"] is True
    assert undo["shoes_and_socks_verified"] is True
    assert undo["max_reconstruction_error"] < 1e-9

    # Exact perspective projection (Lay Sec 2.7)
    d = 10.0
    P = perspective_projection_matrix(d)
    assert np.allclose(P[3, :], [0.0, 0.0, -0.1, 1.0])
    D = to_homogeneous(np.array([[3.0], [2.0], [-5.0]]))
    persp = apply_perspective_projection(D, d)
    assert persp["all_valid"] is True
    assert np.allclose(persp["projected_2d"][:, 0], [2.0, 4.0 / 3.0], atol=1e-9)


def test_polygon_svg_and_obj_parsers() -> None:
    poly = parse_custom_polygon("(0, 0); (2, 0)\n(2, 1); (0, 1)", closed=True)
    assert poly.vertices.shape == (3, 4)

    svg = '<svg viewBox="0 0 100 100"><path d="M 0 0 L 100 0 L 50 100 Z"/></svg>'
    s_svg = parse_svg_path(svg, name="Triangle SVG")
    assert s_svg.dim == 2
    assert s_svg.vertices.shape == (3, 3)
    assert len(s_svg.edges) == 3

    svg_curve = "M 0 0 Q 10 20 20 0 Z"
    s_curve = parse_svg_path(svg_curve)
    assert s_curve.vertices.shape[1] >= 7

    obj = """
    # Simple tetrahedron
    v 0 0 0
    v 1 0 0
    v 0 1 0
    v 0 0 1
    f 1 2 3
    f 1 2 4
    f 2 3 4
    f 1 3 4
    """
    s_obj = parse_obj_mesh(obj, name="Tetrahedron")
    assert s_obj.dim == 3
    assert s_obj.vertices.shape == (4, 4)
    assert len(s_obj.edges) == 6


def test_record_steps_false_matches_traced_results() -> None:
    A = np.array(
        [
            [2.0, 1.0, -1.0],
            [-3.0, -1.0, 2.0],
            [-2.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    traced_rref = rref_with_steps(A, record_steps=True)
    fast_rref = rref_with_steps(A, record_steps=False)
    assert len(traced_rref.steps) > 1
    assert fast_rref.steps == []
    assert np.allclose(fast_rref.ref, traced_rref.ref, atol=1e-12)
    assert np.allclose(fast_rref.rref, traced_rref.rref, atol=1e-12)
    assert fast_rref.pivot_positions == traced_rref.pivot_positions
    assert fast_rref.pivot_cols == traced_rref.pivot_cols
    assert fast_rref.free_cols == traced_rref.free_cols
    assert fast_rref.total_flops == traced_rref.total_flops

    traced_inv = matrix_inverse(A, record_steps=True)
    fast_inv = matrix_inverse(A, record_steps=False)
    assert len(traced_inv.steps) > 1
    assert fast_inv.steps == []
    assert fast_inv.is_invertible == traced_inv.is_invertible
    assert fast_inv.inverse is not None and traced_inv.inverse is not None
    assert np.allclose(fast_inv.inverse, traced_inv.inverse, atol=1e-12)
    assert fast_inv.pivot_cols == traced_inv.pivot_cols
    assert fast_inv.total_flops == traced_inv.total_flops
