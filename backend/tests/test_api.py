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
