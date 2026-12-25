"""FastAPI TestClient integration tests covering all REST endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.main import app

client = TestClient(app)


def test_health_and_catalog_endpoints() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r2 = client.get("/api/shapes", params={"dim": 2})
    assert r2.status_code == 200
    assert len(r2.json()) >= 5

    r3 = client.get("/api/shapes", params={"dim": 3})
    assert r3.status_code == 200
    assert len(r3.json()) >= 5

    rp = client.get("/api/presets")
    assert rp.status_code == 200
    assert len(rp.json()) == 4


def test_evaluate_2d_invertible_and_singular() -> None:
    payload = {
        "dim": 2,
        "shape_name": "Lay's Letter N (Sec 2.7)",
        "steps": [
            {"type": "shear", "params": {"kx": 0.35, "ky": 0.0}},
            {"type": "translate", "params": {"tx": 1.5, "ty": 0.5}},
        ],
        "apply_inverse": True,
        "trace_target": "inverse_M",
        "span_query_b": [1.0, 2.0],
    }
    res = client.post("/api/evaluate", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["hom_is_invertible"] is True
    assert data["diagnostics"]["rank"] == 2
    assert data["diagnostics"]["nullity"] == 0
    assert data["undo"]["is_invertible"] is True
    assert data["undo"]["shoes_and_socks_verified"] is True
    assert data["span_solution"]["is_consistent"] is True
    assert data["trace"]["total_flops"] > 0

    # Singular rank-1 projection
    sing = client.post(
        "/api/evaluate",
        json={
            "dim": 2,
            "shape_name": "Asymmetric House",
            "steps": [{"type": "project", "params": {"mode": "line_angle", "angle": 35.0}}],
            "apply_inverse": True,
            "trace_target": "rref_A",
        },
    )
    assert sing.status_code == 200
    sdata = sing.json()
    assert sdata["hom_is_invertible"] is False
    assert sdata["diagnostics"]["rank"] == 1
    assert sdata["diagnostics"]["nullity"] == 1
    assert sdata["undo"]["is_invertible"] is False
    assert sdata["diagnostics"]["dependence_relation"] is not None


def test_evaluate_3d_perspective_and_clipping() -> None:
    res = client.post(
        "/api/evaluate",
        json={
            "dim": 3,
            "shape_name": "3D House (Lay Sec 2.7)",
            "steps": [{"type": "rotate_y", "params": {"angle": 30.0}}],
            "show_perspective": True,
            "camera_d": 7.5,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["perspective"] is not None
    assert data["perspective"]["all_valid"] is True
    assert len(data["perspective"]["w_factors"]) == 14

    # Small camera_d triggers vertex clipping -> JSON must serialize None cleanly (no NaN error)
    clipped = client.post(
        "/api/evaluate",
        json={
            "dim": 3,
            "shape_name": "3D House (Lay Sec 2.7)",
            "steps": [],
            "show_perspective": True,
            "camera_d": 1.0,
        },
    )
    assert clipped.status_code == 200
    cdata = clipped.json()
    assert cdata["perspective"]["all_valid"] is False
    assert len(cdata["perspective"]["invalid_vertex_indices"]) > 0


def test_parse_endpoints_and_precision_lab() -> None:
    rp = client.post("/api/parse/polygon", json={"text": "0,0; 2,0; 1,2", "closed": True})
    assert rp.status_code == 200
    assert len(rp.json()["vertices"]) == 3

    rs = client.post("/api/parse/svg", json={"svg_text": '<svg><polygon points="0,0 10,0 5,10"/></svg>'})
    assert rs.status_code == 200
    assert rs.json()["dim"] == 2

    ro = client.post("/api/parse/obj", json={"obj_text": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3"})
    assert ro.status_code == 200
    assert ro.json()["dim"] == 3

    r_bad = client.post("/api/parse/obj", json={"obj_text": "not valid obj"})
    assert r_bad.status_code == 400

    # Precision lab endpoint
    pl = client.post(
        "/api/precision-lab",
        json={"A": [[1e-14, 1.0], [1.0, 1.0]], "b": [1.0, 2.0]},
    )
    assert pl.status_code == 200
    pdata = pl.json()
    assert pdata["partial"]["residual_inf"] < 1e-14
    assert pdata["naive"]["residual_inf"] > 1e-5


def test_solve_and_challenges_endpoints() -> None:
    rs = client.post("/api/solve", json={"A": [[2.0, 1.0], [1.0, 3.0]], "b": [5.0, 5.0]})
    assert rs.status_code == 200
    assert rs.json()["is_consistent"] is True

    rc = client.get("/api/challenges")
    assert rc.status_code == 200
    assert len(rc.json()) == 5

    rv = client.post(
        "/api/challenges/rank_one_collapse/validate",
        json={"dim": 2, "steps": [{"type": "project", "params": {"mode": "y_axis"}}]},
    )
    assert rv.status_code == 200
    assert rv.json()["passed"] is True


def test_phase1_new_endpoints_headers_and_limits() -> None:
    # 1. X-Process-Time-Ms middleware header + compute_time_ms & total_flops
    r_eval = client.post(
        "/api/evaluate",
        json={
            "dim": 2,
            "steps": [{"type": "shear", "params": {"kx": 0.5, "ky": 0.0}}],
            "trace_target": "rref_A",
            "exact_rational": True,
        },
    )
    assert r_eval.status_code == 200
    assert "x-process-time-ms" in {k.lower() for k in r_eval.headers}
    edata = r_eval.json()
    assert edata["compute_time_ms"] >= 0.0
    assert edata["trace"]["exact_rational"] is True
    assert edata["trace"]["steps"][0]["matrix_str"] is not None

    # 2. Validation bounds: > 25 pipeline steps -> 422
    too_many = client.post(
        "/api/evaluate",
        json={"dim": 2, "steps": [{"type": "rotate", "params": {"angle": 5}}] * 26},
    )
    assert too_many.status_code == 422

    # 3. Upload size cap > 512 KB -> 413
    oversized = client.post("/api/parse/svg", json={"svg_text": "x" * 513_000})
    assert oversized.status_code == 413

    # 4. POST /api/lu
    r_lu = client.post(
        "/api/lu",
        json={
            "A": [[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]],
            "b": [8.0, -11.0, -3.0],
            "pivoting": True,
        },
    )
    assert r_lu.status_code == 200
    lu_data = r_lu.json()
    assert lu_data["is_singular"] is False
    assert lu_data["reconstruction_error"] < 1e-10
    assert lu_data["solve"]["x"] is not None
    assert lu_data["solve"]["residual_inf"] < 1e-9
    assert len(lu_data["benchmark"]["points"]) == 6

    # 5. POST /api/elementary-decompose
    r_el = client.post("/api/elementary-decompose", json={"A": [[2.0, 1.0], [1.0, 3.0]]})
    assert r_el.status_code == 200
    el_data = r_el.json()
    assert el_data["is_invertible"] is True
    assert el_data["reconstruction_error"] < 1e-10
    assert len(el_data["pipeline_steps"]) == len(el_data["factors"])

    # 6. POST /api/rectangular (3x2 and 2x3)
    r_3x2 = client.post(
        "/api/rectangular",
        json={"A": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], "target_b": [1.0, 2.0, 3.0]},
    )
    assert r_3x2.status_code == 200
    d32 = r_3x2.json()
    assert d32["mode"] == "3x2"
    assert d32["is_one_to_one"] is True
    assert d32["is_onto"] is False
    assert d32["target_in_col_space"] is True

    r_2x3 = client.post(
        "/api/rectangular",
        json={"A": [[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]]},
    )
    assert r_2x3.status_code == 200
    d23 = r_2x3.json()
    assert d23["mode"] == "2x3"
    assert d23["is_one_to_one"] is False
    assert d23["is_onto"] is True
    assert len(d23["nul_basis"]) == 1

    # 7. POST /api/iterate (including k bounds & Sec 1.10 equilibrium)
    r_it = client.post(
        "/api/iterate",
        json={
            "dim": 2,
            "steps": [
                {
                    "type": "custom",
                    "params": {"a11": 0.95, "a12": 0.03, "a21": 0.05, "a22": 0.97, "tx": 0.0, "ty": 0.0},
                }
            ],
            "k": 10,
            "compute_equilibrium": True,
        },
    )
    assert r_it.status_code == 200
    it_data = r_it.json()
    assert len(it_data["frames"]) == 11
    eq = it_data["equilibrium"]["normalized_steady_state"]
    assert abs(eq[0] - 0.375) < 1e-6
    assert abs(eq[1] - 0.625) < 1e-6

    r_it_bad = client.post("/api/iterate", json={"dim": 2, "k": 25})
    assert r_it_bad.status_code == 422

    # 8. POST /api/nonlinear-compare
    r_nl = client.post("/api/nonlinear-compare", json={"map_type": "quadratic_y"})
    assert r_nl.status_code == 200
    nl_data = r_nl.json()
    assert nl_data["preserves_origin"] is True
    assert nl_data["preserves_additivity"] is False
    assert nl_data["preserves_scaling"] is False
    assert nl_data["preserves_segments"] is False

    r_shift = client.post("/api/nonlinear-compare", json={"map_type": "raw_shift"})
    assert r_shift.status_code == 200
    s_data = r_shift.json()
    assert s_data["preserves_origin"] is False
    assert s_data["preserves_segments"] is True

    # 9. Precision lab includes exact rational ground truth
    pl = client.post(
        "/api/precision-lab",
        json={"A": [[1e-14, 1.0], [1.0, 1.0]], "b": [1.0, 2.0]},
    )
    assert pl.status_code == 200
    pdata = pl.json()
    assert pdata["exact"] is not None
    assert pdata["exact"]["solution_str"] is not None
    assert pdata["exact"]["partial_error_vs_exact"] < 1e-13
    assert pdata["exact"]["naive_error_vs_exact"] > 1e-4
