"""2D (3x3) and 3D (4x4) Homogeneous Transformation Matrices, Perspective & Challenges.

Academic Scope (Lay, Lay, & McDonald, 5th Ed., Chapters 1 & 2):
    - Sec 1.8-1.9: Standard geometric transformations in R^2.
    - Sec 2.1: Composition M = A_k ... A_2 A_1 and non-commutativity (AB != BA).
    - Sec 2.2: Inverse transformations and Shoes-and-Socks property.
    - Sec 2.4: Partitioned (block) matrix form [[A, b], [0^T, 1]].
    - Sec 2.7: Homogeneous coordinates and 3D perspective projection onto z = 0
      from a viewer at (0, 0, d).

Constraint:
    Zero calls to ``numpy.linalg`` or ``scipy.linalg``. Zero Chapter 3+ concepts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .la_core import (
    DEFAULT_TOL,
    InverseResult,
    PivotingMode,
    analyze_matrix,
    clean_matrix,
    format_matrix_latex,
    format_vector_latex,
    matrix_inverse,
    null_space_basis,
    partition_homogeneous_matrix,
    solve_linear_system,
)


@dataclass
class TransformStep:
    """Single named homogeneous transformation step in a pipeline."""

    name: str
    label: str
    matrix: np.ndarray
    dim: int  # 2 for 3x3 homogeneous, 3 for 4x4 homogeneous
    params: dict[str, Any] = field(default_factory=dict)


# ===========================================================================
# 2D Homogeneous Transformation Matrices (3x3 acting on [x, y, 1]^T)
# ===========================================================================


def translation_2d(tx: float, ty: float) -> np.ndarray:
    """2D translation by (tx, ty) in homogeneous coordinates (Sec 2.7)."""
    return clean_matrix(
        np.array(
            [
                [1.0, 0.0, float(tx)],
                [0.0, 1.0, float(ty)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def rotation_2d(angle_deg: float) -> np.ndarray:
    """2D counterclockwise rotation about the origin by angle_deg (Sec 1.9, 2.7)."""
    rad = np.radians(float(angle_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return clean_matrix(
        np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def scaling_2d(sx: float, sy: float) -> np.ndarray:
    """2D contraction/expansion along x and y axes (Sec 1.9, 2.7)."""
    return clean_matrix(
        np.array(
            [
                [float(sx), 0.0, 0.0],
                [0.0, float(sy), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def shear_2d(kx: float = 0.0, ky: float = 0.0) -> np.ndarray:
    """2D horizontal (kx) and/or vertical (ky) shear (Sec 1.9 Table 3)."""
    return clean_matrix(
        np.array(
            [
                [1.0, float(kx), 0.0],
                [float(ky), 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def reflection_2d(mode: str = "x_axis", angle_deg: float = 0.0) -> np.ndarray:
    """2D reflection matrix (Sec 1.9 Table 1)."""
    if mode == "x_axis":
        A = [[1.0, 0.0], [0.0, -1.0]]
    elif mode == "y_axis":
        A = [[-1.0, 0.0], [0.0, 1.0]]
    elif mode == "y_eq_x":
        A = [[0.0, 1.0], [1.0, 0.0]]
    elif mode == "y_eq_neg_x":
        A = [[0.0, -1.0], [-1.0, 0.0]]
    elif mode == "origin":
        A = [[-1.0, 0.0], [0.0, -1.0]]
    elif mode == "line_angle":
        return clean_matrix(
            rotation_2d(angle_deg) @ reflection_2d("x_axis") @ rotation_2d(-angle_deg)
        )
    else:
        raise ValueError(f"Unknown 2D reflection mode: {mode!r}")

    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = np.array(A, dtype=np.float64)
    return clean_matrix(M)


def projection_2d(mode: str = "x_axis", angle_deg: float = 0.0) -> np.ndarray:
    """2D singular projection matrix (Sec 1.9 Table 4 — rank collapse)."""
    if mode == "x_axis":
        return clean_matrix(
            np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        )
    if mode == "y_axis":
        return clean_matrix(
            np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        )
    if mode == "line_angle":
        return clean_matrix(
            rotation_2d(angle_deg) @ projection_2d("x_axis") @ rotation_2d(-angle_deg)
        )
    if mode == "origin":
        return clean_matrix(
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        )
    raise ValueError(f"Unknown 2D projection mode: {mode!r}")


def custom_affine_2d(
    a11: float,
    a12: float,
    a21: float,
    a22: float,
    tx: float = 0.0,
    ty: float = 0.0,
) -> np.ndarray:
    """Custom 2D affine matrix in partitioned block form [[A, b], [0^T, 1]]."""
    return clean_matrix(
        np.array(
            [
                [float(a11), float(a12), float(tx)],
                [float(a21), float(a22), float(ty)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


# ===========================================================================
# 3D Homogeneous Transformation Matrices (4x4 acting on [x, y, z, 1]^T)
# ===========================================================================


def translation_3d(tx: float, ty: float, tz: float) -> np.ndarray:
    """3D translation by (tx, ty, tz) in homogeneous coordinates (Sec 2.7)."""
    return clean_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0, float(tx)],
                [0.0, 1.0, 0.0, float(ty)],
                [0.0, 0.0, 1.0, float(tz)],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def rotation_3d_x(angle_deg: float) -> np.ndarray:
    """3D right-hand rotation about the x-axis by angle_deg (Sec 2.7)."""
    rad = np.radians(float(angle_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return clean_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c, -s, 0.0],
                [0.0, s, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def rotation_3d_y(angle_deg: float) -> np.ndarray:
    """3D right-hand rotation about the y-axis by angle_deg (Sec 2.7)."""
    rad = np.radians(float(angle_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return clean_matrix(
        np.array(
            [
                [c, 0.0, s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def rotation_3d_z(angle_deg: float) -> np.ndarray:
    """3D right-hand rotation about the z-axis by angle_deg (Sec 2.7)."""
    rad = np.radians(float(angle_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return clean_matrix(
        np.array(
            [
                [c, -s, 0.0, 0.0],
                [s, c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def scaling_3d(sx: float, sy: float, sz: float) -> np.ndarray:
    """3D scaling along x, y, z axes (Sec 2.7)."""
    return clean_matrix(
        np.array(
            [
                [float(sx), 0.0, 0.0, 0.0],
                [0.0, float(sy), 0.0, 0.0],
                [0.0, 0.0, float(sz), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def shear_3d(
    xy: float = 0.0,
    xz: float = 0.0,
    yx: float = 0.0,
    yz: float = 0.0,
    zx: float = 0.0,
    zy: float = 0.0,
) -> np.ndarray:
    """3D shear transformation matrix."""
    return clean_matrix(
        np.array(
            [
                [1.0, float(xy), float(xz), 0.0],
                [float(yx), 1.0, float(yz), 0.0],
                [float(zx), float(zy), 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )


def reflection_3d(plane: str = "xy") -> np.ndarray:
    """3D reflection across a coordinate plane or through the origin."""
    diag_map = {
        "xy": (1.0, 1.0, -1.0),
        "xz": (1.0, -1.0, 1.0),
        "yz": (-1.0, 1.0, 1.0),
        "origin": (-1.0, -1.0, -1.0),
    }
    if plane not in diag_map:
        raise ValueError(f"Unknown 3D reflection plane: {plane!r}")
    sx, sy, sz = diag_map[plane]
    return scaling_3d(sx, sy, sz)


def projection_3d(target: str = "xy_plane") -> np.ndarray:
    """3D singular projection matrix illustrating geometric rank collapse."""
    diag_map = {
        "xy_plane": (1.0, 1.0, 0.0),
        "xz_plane": (1.0, 0.0, 1.0),
        "yz_plane": (0.0, 1.0, 1.0),
        "x_axis": (1.0, 0.0, 0.0),
        "y_axis": (0.0, 1.0, 0.0),
        "z_axis": (0.0, 0.0, 1.0),
        "origin": (0.0, 0.0, 0.0),
    }
    if target not in diag_map:
        raise ValueError(f"Unknown 3D projection target: {target!r}")
    sx, sy, sz = diag_map[target]
    return scaling_3d(sx, sy, sz)


def custom_affine_3d(
    A_3x3: np.ndarray,
    b_3: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    """Custom 3D affine matrix in partitioned block form [[A, b], [0^T, 1]]."""
    A_arr = np.asarray(A_3x3, dtype=np.float64)
    if A_arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 linear block, got {A_arr.shape}.")
    b_arr = (
        np.zeros(3, dtype=np.float64)
        if b_3 is None
        else np.asarray(b_3, dtype=np.float64).reshape(3)
    )
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = A_arr
    M[:3, 3] = b_arr
    return clean_matrix(M)


# ===========================================================================
# Spec Builder for REST API Payloads
# ===========================================================================


def build_step_from_spec(
    dim: int,
    op_type: str,
    params: dict[str, Any] | None = None,
    label: str | None = None,
) -> TransformStep:
    """Construct a validated ``TransformStep`` from a JSON-friendly op spec."""
    p = params or {}
    if dim == 2:
        if op_type == "rotate":
            ang = float(p.get("angle", 45.0))
            return TransformStep("rotate", label or f"Rotate {ang:g}°", rotation_2d(ang), 2, {"angle": ang})
        if op_type == "translate":
            tx, ty = float(p.get("tx", 0.0)), float(p.get("ty", 0.0))
            return TransformStep("translate", label or f"Translate ({tx:g}, {ty:g})", translation_2d(tx, ty), 2, {"tx": tx, "ty": ty})
        if op_type == "scale":
            sx, sy = float(p.get("sx", 1.0)), float(p.get("sy", 1.0))
            return TransformStep("scale", label or f"Scale ({sx:g}, {sy:g})", scaling_2d(sx, sy), 2, {"sx": sx, "sy": sy})
        if op_type == "shear":
            kx, ky = float(p.get("kx", 0.0)), float(p.get("ky", 0.0))
            return TransformStep("shear", label or f"Shear ({kx:g}, {ky:g})", shear_2d(kx, ky), 2, {"kx": kx, "ky": ky})
        if op_type == "reflect":
            mode = str(p.get("mode", "x_axis"))
            ang = float(p.get("angle", 0.0))
            default_lbl = f"Reflect ({mode}{f' {ang:g}°' if mode == 'line_angle' else ''})"
            return TransformStep("reflect", label or default_lbl, reflection_2d(mode, ang), 2, {"mode": mode, "angle": ang})
        if op_type == "project":
            mode = str(p.get("mode", "x_axis"))
            ang = float(p.get("angle", 0.0))
            default_lbl = f"Project ({mode}{f' {ang:g}°' if mode == 'line_angle' else ''})"
            return TransformStep("project", label or default_lbl, projection_2d(mode, ang), 2, {"mode": mode, "angle": ang})
        if op_type == "custom":
            a11 = float(p.get("a11", 1.0))
            a12 = float(p.get("a12", 0.0))
            a21 = float(p.get("a21", 0.0))
            a22 = float(p.get("a22", 1.0))
            tx = float(p.get("tx", 0.0))
            ty = float(p.get("ty", 0.0))
            mat = custom_affine_2d(a11, a12, a21, a22, tx, ty)
            return TransformStep(
                "custom",
                label or "Custom 2D Affine",
                mat,
                2,
                {"a11": a11, "a12": a12, "a21": a21, "a22": a22, "tx": tx, "ty": ty},
            )
        raise ValueError(f"Unknown 2D transform type: {op_type!r}")

    if dim == 3:
        if op_type == "rotate_x":
            ang = float(p.get("angle", 30.0))
            return TransformStep("rotate_x", label or f"Rotate X {ang:g}°", rotation_3d_x(ang), 3, {"angle": ang})
        if op_type == "rotate_y":
            ang = float(p.get("angle", 30.0))
            return TransformStep("rotate_y", label or f"Rotate Y {ang:g}°", rotation_3d_y(ang), 3, {"angle": ang})
        if op_type == "rotate_z":
            ang = float(p.get("angle", 30.0))
            return TransformStep("rotate_z", label or f"Rotate Z {ang:g}°", rotation_3d_z(ang), 3, {"angle": ang})
        if op_type == "translate":
            tx, ty, tz = float(p.get("tx", 0.0)), float(p.get("ty", 0.0)), float(p.get("tz", 0.0))
            return TransformStep("translate", label or f"Translate ({tx:g}, {ty:g}, {tz:g})", translation_3d(tx, ty, tz), 3, {"tx": tx, "ty": ty, "tz": tz})
        if op_type == "scale":
            sx, sy, sz = float(p.get("sx", 1.0)), float(p.get("sy", 1.0)), float(p.get("sz", 1.0))
            return TransformStep("scale", label or f"Scale ({sx:g}, {sy:g}, {sz:g})", scaling_3d(sx, sy, sz), 3, {"sx": sx, "sy": sy, "sz": sz})
        if op_type == "shear":
            xy = float(p.get("xy", 0.0))
            xz = float(p.get("xz", 0.0))
            yx = float(p.get("yx", 0.0))
            yz = float(p.get("yz", 0.0))
            zx = float(p.get("zx", 0.0))
            zy = float(p.get("zy", 0.0))
            mat = shear_3d(xy=xy, xz=xz, yx=yx, yz=yz, zx=zx, zy=zy)
            return TransformStep("shear", label or f"Shear (xy={xy:g}, xz={xz:g})", mat, 3, {"xy": xy, "xz": xz, "yx": yx, "yz": yz, "zx": zx, "zy": zy})
        if op_type == "reflect":
            plane = str(p.get("plane", "xy"))
            return TransformStep("reflect", label or f"Reflect ({plane})", reflection_3d(plane), 3, {"plane": plane})
        if op_type == "project":
            target = str(p.get("target", "xy_plane"))
            return TransformStep("project", label or f"Project ({target})", projection_3d(target), 3, {"target": target})
        if op_type == "custom":
            A_raw = p.get("A", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            b_raw = p.get("b", [0.0, 0.0, 0.0])
            mat = custom_affine_3d(np.asarray(A_raw, dtype=np.float64), b_raw)
            return TransformStep("custom", label or "Custom 3D Affine", mat, 3, {"A": A_raw, "b": b_raw})
        raise ValueError(f"Unknown 3D transform type: {op_type!r}")

    raise ValueError(f"Unsupported dimension {dim}; expected 2 or 3.")


# ===========================================================================
# Sec 2.7: 3D Perspective Projection onto z = 0 from Viewer at (0, 0, d)
# ===========================================================================


def perspective_projection_matrix(d: float) -> np.ndarray:
    """Return the exact Lay Sec 2.7 4x4 perspective projection matrix."""
    d_val = float(d)
    if d_val <= 0.0:
        raise ValueError(f"Viewer distance d must be strictly positive, got {d_val}.")
    return clean_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0 / d_val, 1.0],
            ],
            dtype=np.float64,
        )
    )


def apply_perspective_projection(
    D_hom: np.ndarray,
    d: float,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Apply Lay Sec 2.7 perspective projection to a 4xV homogeneous data matrix."""
    D = np.asarray(D_hom, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != 4:
        raise ValueError(f"Expected 4xV 3D homogeneous matrix, got shape {D.shape}.")

    P = perspective_projection_matrix(d)
    raw = clean_matrix(P @ D, tol=DEFAULT_TOL)
    w = raw[3, :]

    n_verts = D.shape[1]
    proj_hom = np.full((4, n_verts), np.nan, dtype=np.float64)
    invalid_indices: list[int] = []

    for j in range(n_verts):
        if w[j] <= tol:
            invalid_indices.append(j)
        else:
            proj_hom[0, j] = raw[0, j] / w[j]
            proj_hom[1, j] = raw[1, j] / w[j]
            proj_hom[2, j] = 0.0
            proj_hom[3, j] = 1.0

    valid_mask = ~np.isnan(proj_hom)
    proj_hom[valid_mask & (np.abs(proj_hom) < DEFAULT_TOL)] = 0.0

    return {
        "P": P,
        "d": float(d),
        "raw_homogeneous": raw,
        "w_factors": w,
        "projected_hom": proj_hom,
        "projected_2d": proj_hom[:2, :],
        "invalid_vertex_indices": invalid_indices,
        "all_valid": len(invalid_indices) == 0,
    }


# ===========================================================================
# Sec 2.1, 2.2, 2.7: Composition, Non-Commutativity & Inverse Verification
# ===========================================================================


def compose_transforms(steps: list[TransformStep], dim: int) -> np.ndarray:
    """Compose [T_1, T_2, ..., T_k] into M = A_k ... A_2 A_1 (Sec 2.1, 2.7)."""
    size = dim + 1
    M = np.eye(size, dtype=np.float64)
    for step in steps:
        if step.matrix.shape != (size, size):
            raise ValueError(
                f"Step {step.label!r} has shape {step.matrix.shape}, expected {(size, size)}."
            )
        M = step.matrix @ M
    return clean_matrix(M)


def compose_reversed(steps: list[TransformStep], dim: int) -> np.ndarray:
    """Compose steps in reversed order M_rev = A_1 A_2 ... A_k (Sec 2.1 AB != BA)."""
    return compose_transforms(list(reversed(steps)), dim)


def commutator_check(
    A: np.ndarray,
    B: np.ndarray,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Compare AB and BA to test commutativity (Sec 2.1)."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    AB = clean_matrix(A_arr @ B_arr)
    BA = clean_matrix(B_arr @ A_arr)
    diff = clean_matrix(AB - BA)
    max_diff = float(np.max(np.abs(diff)))
    return {
        "AB": AB,
        "BA": BA,
        "diff": diff,
        "max_diff": max_diff,
        "commutes": max_diff <= tol,
    }


def apply_transform(M: np.ndarray, D_hom: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Apply homogeneous matrix M to vertex data matrix D_hom (Sec 2.7)."""
    M_arr = np.asarray(M, dtype=np.float64)
    D_arr = np.asarray(D_hom, dtype=np.float64)
    if M_arr.shape[1] != D_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes for M @ D: M is {M_arr.shape}, D is {D_arr.shape}."
        )
    transformed = M_arr @ D_arr
    w = transformed[-1, :]
    if not np.allclose(w, 1.0, atol=tol):
        out = np.full_like(transformed, np.nan, dtype=np.float64)
        for j in range(transformed.shape[1]):
            if abs(w[j]) > tol:
                out[:, j] = transformed[:, j] / w[j]
        valid = ~np.isnan(out)
        out[valid & (np.abs(out) < DEFAULT_TOL)] = 0.0
        return out
    return clean_matrix(transformed)


def transform_about_point(
    M_linear: np.ndarray,
    center: list[float] | np.ndarray,
) -> np.ndarray:
    """Build T(center) * M_linear * T(-center) for fixed-point transforms (Sec 2.7)."""
    c = np.asarray(center, dtype=np.float64).reshape(-1)
    if c.size == 2:
        return clean_matrix(
            translation_2d(c[0], c[1]) @ M_linear @ translation_2d(-c[0], -c[1])
        )
    if c.size == 3:
        return clean_matrix(
            translation_3d(c[0], c[1], c[2])
            @ M_linear
            @ translation_3d(-c[0], -c[1], -c[2])
        )
    raise ValueError(f"Center must have 2 or 3 coordinates, got {c.size}.")


def verify_inverse_undo(
    M: np.ndarray,
    D_hom: np.ndarray,
    steps: list[TransformStep] | None = None,
    pivoting: PivotingMode = "partial",
    inv_res: InverseResult | None = None,
    D_transformed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Attempt to invert M via [M | I] ~ [I | M^-1] and recover D from M D (Sec 2.2)."""
    if inv_res is None:
        inv_res = matrix_inverse(M, pivoting=pivoting, record_steps=False)
    if D_transformed is None:
        D_transformed = apply_transform(M, D_hom)

    if not inv_res.is_invertible or inv_res.inverse is None:
        return {
            "is_invertible": False,
            "inverse_result": inv_res,
            "D_transformed": D_transformed,
            "D_restored": None,
            "max_reconstruction_error": None,
            "product_check_error": None,
            "shoes_and_socks_verified": False,
            "shoes_and_socks_matrix": None,
        }

    M_inv = inv_res.inverse
    D_restored = apply_transform(M_inv, D_transformed)
    recon_err = float(np.max(np.abs(D_restored - D_hom)))

    n = M.shape[0]
    I_n = np.eye(n, dtype=np.float64)
    prod_err = max(
        float(np.max(np.abs(M_inv @ M - I_n))),
        float(np.max(np.abs(M @ M_inv - I_n))),
    )

    shoes_verified = False
    shoes_mat: np.ndarray | None = None
    if steps:
        inv_steps: list[np.ndarray] = []
        all_steps_inv = True
        for st in steps:
            r = matrix_inverse(st.matrix, pivoting=pivoting, record_steps=False)
            if not r.is_invertible or r.inverse is None:
                all_steps_inv = False
                break
            inv_steps.append(r.inverse)
        if all_steps_inv and inv_steps:
            prod = np.eye(n, dtype=np.float64)
            for inv_i in inv_steps:
                prod = prod @ inv_i
            shoes_mat = clean_matrix(prod)
            shoes_verified = bool(np.allclose(shoes_mat, M_inv, atol=1e-7))

    return {
        "is_invertible": True,
        "inverse_result": inv_res,
        "D_transformed": D_transformed,
        "D_restored": D_restored,
        "max_reconstruction_error": recon_err,
        "product_check_error": prod_err,
        "shoes_and_socks_verified": shoes_verified,
        "shoes_and_socks_matrix": shoes_mat,
    }


# ===========================================================================
# Quick Presets & Interactive Lay Ch. 1-2 Challenges
# ===========================================================================


def get_quick_presets() -> list[dict[str, Any]]:
    """Return structured presets for the TopBar quick demo buttons."""
    return [
        {
            "id": "non_commutativity",
            "title": "Non-Commutativity",
            "section": "Sec 2.1",
            "dim": 2,
            "shape_name": "Asymmetric House",
            "description": "Rotate 90° then Translate (3, 0) vs. reversed order (BA ≠ AB).",
            "apply_inverse": False,
            "show_perspective": False,
            "show_basis": False,
            "show_grid": False,
            "show_subspaces": False,
            "overlay_swapped": True,
            "camera_d": 8.0,
            "steps": [
                {"type": "rotate", "label": "Rotate 90°", "params": {"angle": 90.0}},
                {"type": "translate", "label": "Translate (3, 0)", "params": {"tx": 3.0, "ty": 0.0}},
            ],
        },
        {
            "id": "inverse_undo",
            "title": "Exact Inverse Undo",
            "section": "Sec 2.2",
            "dim": 2,
            "shape_name": "Lay's Letter N (Sec 2.7)",
            "description": "Italicize & shift Lay's Letter N, then recover D via [M | I] ~ [I | M⁻¹].",
            "apply_inverse": True,
            "show_perspective": False,
            "show_basis": True,
            "show_grid": True,
            "show_subspaces": False,
            "overlay_swapped": False,
            "camera_d": 8.0,
            "steps": [
                {"type": "shear", "label": "Shear (0.35, 0)", "params": {"kx": 0.35, "ky": 0.0}},
                {"type": "scale", "label": "Scale (0.85, 1)", "params": {"sx": 0.85, "sy": 1.0}},
                {"type": "translate", "label": "Translate (1.5, 0.5)", "params": {"tx": 1.5, "ty": 0.5}},
            ],
        },
        {
            "id": "rank_collapse",
            "title": "Rank Collapse",
            "section": "Sec 2.8–2.9",
            "dim": 2,
            "shape_name": "Asymmetric House",
            "description": "Project onto a 35° line: rank drops to 1/2, Col(A) is a line, Nul(A) → 0.",
            "apply_inverse": False,
            "show_perspective": False,
            "show_basis": True,
            "show_grid": True,
            "show_subspaces": True,
            "overlay_swapped": False,
            "camera_d": 8.0,
            "steps": [
                {
                    "type": "project",
                    "label": "Project onto 35° Line",
                    "params": {"mode": "line_angle", "angle": 35.0},
                },
            ],
        },
        {
            "id": "perspective_3d",
            "title": "3D Perspective",
            "section": "Sec 2.7",
            "dim": 3,
            "shape_name": "3D House (Lay Sec 2.7)",
            "description": "Project the 3D House onto z = 0 from viewer (0, 0, d) with live camera split-screen.",
            "apply_inverse": False,
            "show_perspective": True,
            "show_basis": False,
            "show_grid": False,
            "show_subspaces": False,
            "overlay_swapped": False,
            "camera_d": 7.5,
            "steps": [
                {"type": "rotate_y", "label": "Rotate Y 30°", "params": {"angle": 30.0}},
                {"type": "rotate_x", "label": "Rotate X 12°", "params": {"angle": 12.0}},
                {
                    "type": "translate",
                    "label": "Translate (0, 0, -2)",
                    "params": {"tx": 0.0, "ty": 0.0, "tz": -2.0},
                },
            ],
        },
    ]


def get_challenges() -> list[dict[str, Any]]:
    """Return interactive Lay Chapters 1-2 mini-challenges validated by the backend."""
    return [
        {
            "id": "non_commutative_target",
            "title": "Break Commutativity",
            "section": "Sec 2.1",
            "dim": 2,
            "difficulty": "Beginner",
            "goal": "Build a 2D pipeline with at least 2 steps whose forward and reversed compositions differ (M_fwd ≠ M_rev) AND maps the basis point (1, 0) to (3, 1).",
            "hint": "Try Rotate 90° first, then Translate (3, 0)! Check where (1, 0) goes: (1, 0) → (0, 1) → (3, 1).",
        },
        {
            "id": "rank_one_collapse",
            "title": "Flatten 2D Space (Rank 1)",
            "section": "Sec 2.8–2.9",
            "dim": 2,
            "difficulty": "Beginner",
            "goal": "Build a singular 2D pipeline whose linear block A has rank(A) = 1 and nullity(A) = 1 (collapsing ℝ² onto a 1D line).",
            "hint": "Add a Projection (Singular) onto an axis or angled line, or a Custom matrix with linearly dependent columns.",
        },
        {
            "id": "fixed_point_rotation",
            "title": "Rotate Around (2, 1)",
            "section": "Sec 2.7",
            "dim": 2,
            "difficulty": "Intermediate",
            "goal": "Build a 2D pipeline that rotates by 90° counterclockwise while leaving the point (2, 1) completely fixed: M [2, 1, 1]ᵀ = [2, 1, 1]ᵀ.",
            "hint": "Use Lay Sec 2.7 conjugation: 1) Translate (-2, -1), 2) Rotate 90°, 3) Translate (2, 1).",
        },
        {
            "id": "invertible_shear_stack",
            "title": "Shoes-and-Socks Recovery",
            "section": "Sec 2.2–2.3",
            "dim": 2,
            "difficulty": "Beginner",
            "goal": "Build an invertible 2D pipeline with ≥ 2 steps containing at least one non-zero Shear so that (A_k⋯A_1)⁻¹ = A_1⁻¹⋯A_k⁻¹ holds.",
            "hint": "Add a Shear (e.g., kx = 0.5) combined with a Rotation, Scale (non-zero), or Translation.",
        },
        {
            "id": "flatten_3d_plane",
            "title": "3D Shadow Projection (Rank 2)",
            "section": "Sec 2.8–2.9",
            "dim": 3,
            "difficulty": "Intermediate",
            "goal": "Switch to 3D mode and construct a pipeline whose 3×3 linear block A has rank(A) = 2 and nullity(A) = 1.",
            "hint": "In 3D mode, add a Projection onto xy_plane, xz_plane, or yz_plane (optionally preceded by a 3D rotation).",
        },
    ]


def validate_challenge(
    challenge_id: str,
    dim: int,
    steps: list[TransformStep],
) -> dict[str, Any]:
    """Validate an active transformation pipeline against a Lay Ch. 1-2 challenge."""
    catalog = {c["id"]: c for c in get_challenges()}
    if challenge_id not in catalog:
        raise ValueError(f"Unknown challenge_id: {challenge_id!r}")

    ch = catalog[challenge_id]
    if dim != ch["dim"]:
        return {
            "challenge_id": challenge_id,
            "passed": False,
            "feedback": f"Switch workspace to {ch['dim']}D mode to attempt '{ch['title']}'.",
            "details": {"expected_dim": ch["dim"], "actual_dim": dim},
        }

    M = compose_transforms(steps, dim)
    blocks = partition_homogeneous_matrix(M)
    A = blocks["A"]
    diag = analyze_matrix(A, record_steps=False)

    if challenge_id == "non_commutative_target":
        if len(steps) < 2:
            return {
                "challenge_id": challenge_id,
                "passed": False,
                "feedback": "Add at least 2 transformations to test non-commutativity.",
                "details": {"step_count": len(steps)},
            }
        M_rev = compose_reversed(steps, dim)
        max_diff = float(np.max(np.abs(M - M_rev)))
        img = apply_transform(M, np.array([[1.0], [0.0], [1.0]], dtype=np.float64))
        pt_err = float(np.max(np.abs(img[:2, 0] - np.array([3.0, 1.0]))))
        passed = (max_diff > 1e-6) and (pt_err < 1e-2)
        feedback = (
            f"Solved! M_fwd ≠ M_rev (max diff = {max_diff:.3f}) and M(1, 0) = ({img[0, 0]:.2f}, {img[1, 0]:.2f})."
            if passed
            else f"Not quite yet: max |M_fwd − M_rev| = {max_diff:.3f}, and (1, 0) mapped to ({img[0, 0]:.2f}, {img[1, 0]:.2f}) instead of (3, 1)."
        )
        return {
            "challenge_id": challenge_id,
            "passed": passed,
            "feedback": feedback,
            "details": {"max_commutator_diff": max_diff, "mapped_point": [float(img[0, 0]), float(img[1, 0])]},
        }

    if challenge_id == "rank_one_collapse":
        passed = diag.rank == 1 and diag.nullity == 1
        feedback = (
            "Solved! rank(A) = 1 and nullity(A) = 1 — 2D space collapsed onto the 1D line Col(A)."
            if passed
            else f"Currently rank(A) = {diag.rank}, nullity(A) = {diag.nullity}. Need rank = 1 and nullity = 1."
        )
        return {
            "challenge_id": challenge_id,
            "passed": passed,
            "feedback": feedback,
            "details": {"rank": diag.rank, "nullity": diag.nullity},
        }

    if challenge_id == "fixed_point_rotation":
        target_A = rotation_2d(90.0)[:2, :2]
        rot_err = float(np.max(np.abs(A - target_A)))
        pt = np.array([[2.0], [1.0], [1.0]], dtype=np.float64)
        img = apply_transform(M, pt)
        fix_err = float(np.max(np.abs(img[:2, 0] - np.array([2.0, 1.0]))))
        passed = rot_err < 1e-2 and fix_err < 1e-2
        feedback = (
            "Solved! Linear block A = R(90°) and the fixed center (2, 1) stayed invariant."
            if passed
            else f"Not yet: rotation error = {rot_err:.3f}; center (2, 1) moved to ({img[0, 0]:.2f}, {img[1, 0]:.2f})."
        )
        return {
            "challenge_id": challenge_id,
            "passed": passed,
            "feedback": feedback,
            "details": {"rotation_error": rot_err, "center_image": [float(img[0, 0]), float(img[1, 0])]},
        }

    if challenge_id == "invertible_shear_stack":
        has_shear = any(
            s.name == "shear" and (abs(float(s.params.get("kx", 0.0))) > 1e-6 or abs(float(s.params.get("ky", 0.0))) > 1e-6)
            for s in steps
        )
        inv = matrix_inverse(M, record_steps=False)
        passed = len(steps) >= 2 and has_shear and inv.is_invertible
        feedback = (
            f"Solved! Composite M is invertible (rank 3/3) in {inv.total_flops} flops and obeys Shoes-and-Socks."
            if passed
            else "Need ≥ 2 steps including a non-zero Shear, with an invertible composite matrix M."
        )
        return {
            "challenge_id": challenge_id,
            "passed": passed,
            "feedback": feedback,
            "details": {"step_count": len(steps), "has_shear": has_shear, "is_invertible": inv.is_invertible},
        }

    # flatten_3d_plane
    passed = diag.rank == 2 and diag.nullity == 1
    feedback = (
        "Solved! rank(A) = 2 and nullity(A) = 1 — 3D geometry flattened onto a 2D plane Col(A)."
        if passed
        else f"Currently rank(A) = {diag.rank}, nullity(A) = {diag.nullity}. Need rank = 2 and nullity = 1."
    )
    return {
        "challenge_id": challenge_id,
        "passed": passed,
        "feedback": feedback,
        "details": {"rank": diag.rank, "nullity": diag.nullity},
    }


# ===========================================================================
# Sec 1.9, 2.8-2.9: Cross-Dimension Rectangular Maps (3x2 & 2x3)
# ===========================================================================


def evaluate_rectangular_map(
    matrix: np.ndarray,
    source_vertices: np.ndarray,
    target_b: np.ndarray | list[float] | None = None,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """Evaluate a 3x2 (R^2 -> R^3) or 2x3 (R^3 -> R^2) linear transformation T(x) = Ax."""
    A = clean_matrix(np.asarray(matrix, dtype=np.float64), tol=tol)
    if A.ndim != 2 or A.shape not in ((3, 2), (2, 3)):
        raise ValueError(
            f"Rectangular map matrix must be 3x2 (R²→R³) or 2x3 (R³→R²); got shape {A.shape}."
        )
    m, n = A.shape

    src_arr = np.asarray(source_vertices, dtype=np.float64)
    if src_arr.ndim != 2 or src_arr.shape[0] not in (n, n + 1):
        raise ValueError(
            f"Expected source_vertices with {n} (Cartesian) or {n + 1} (homogeneous) rows; "
            f"got shape {src_arr.shape}."
        )
    X_src = clean_matrix(src_arr[:n, :], tol=tol)
    Y_mapped = clean_matrix(A @ X_src, tol=tol)

    diag = analyze_matrix(A, tol=tol, record_steps=False)

    # Solve Ax = b for target_b (default to first mapped vertex for 2x3 fiber display)
    b_vec: np.ndarray | None = None
    if target_b is not None:
        b_vec = np.asarray(target_b, dtype=np.float64).reshape(-1)
        if b_vec.shape[0] != m:
            raise ValueError(f"target_b must have length {m}, got {b_vec.shape[0]}.")
    elif m == 2 and n == 3 and Y_mapped.shape[1] > 0:
        b_vec = Y_mapped[:, 0].copy()
    elif m == 3 and n == 2:
        b_vec = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    target_sol = solve_linear_system(A, b_vec, tol=tol, record_steps=False) if b_vec is not None else None

    col_tex = (
        r"\left\{ " + r",\; ".join(format_vector_latex(v) for v in diag.col_basis) + r" \right\}"
        if diag.col_basis
        else r"\{\mathbf{0}\}"
    )
    nul_tex = (
        r"\left\{ " + r",\; ".join(format_vector_latex(v) for v in diag.nul_basis) + r" \right\}"
        if diag.nul_basis
        else r"\{\mathbf{0}\}"
    )

    mode = "3x2" if (m, n) == (3, 2) else "2x3"
    if mode == "3x2":
        theorem_note = (
            "By Lay Sec 1.9 Thm 12: A 3×2 matrix has at most 2 pivots, so it can NEVER have a "
            "pivot in all 3 rows (never onto ℝ³). It is one-to-one iff its 2 columns are linearly "
            "independent (rank = 2), embedding ℝ² as a 2D plane through the origin in ℝ³."
        )
    else:
        theorem_note = (
            "By Lay Sec 1.9 Thm 12: A 2×3 matrix has at most 2 pivots across 3 columns, so it ALWAYS "
            "has at least 1 free variable (never one-to-one). Every 2D point b ∈ Col(A) has an "
            "entire fiber p + Nul(A) in ℝ³ collapsing onto it."
        )

    return {
        "mode": mode,
        "shape": (m, n),
        "A": A,
        "A_latex": format_matrix_latex(A),
        "rref": diag.rref_result.rref,
        "rref_latex": format_matrix_latex(diag.rref_result.rref),
        "source_vertices": X_src,
        "mapped_vertices": Y_mapped,
        "rank": diag.rank,
        "nullity": diag.nullity,
        "is_one_to_one": diag.is_one_to_one,
        "is_onto": diag.is_onto,
        "pivot_cols": diag.rref_result.pivot_cols,
        "free_cols": diag.rref_result.free_cols,
        "col_basis": diag.col_basis,
        "col_basis_latex": col_tex,
        "nul_basis": diag.nul_basis,
        "nul_basis_latex": nul_tex,
        "geometric_description": diag.geometric_collapse_description,
        "theorem_note": theorem_note,
        "target_b": b_vec,
        "target_in_col_space": target_sol.is_consistent if target_sol is not None else None,
        "fiber_particular": target_sol.particular if target_sol is not None else None,
        "fiber_directions": target_sol.homogeneous_basis if target_sol is not None else [],
        "target_parametric_latex": target_sol.parametric_latex if target_sol is not None else None,
    }


# ===========================================================================
# Sec 1.10 & 2.1: Matrix Powers M^k & Population Migration Equilibrium
# ===========================================================================


def iterate_matrix_powers(
    M: np.ndarray,
    initial_vertices: np.ndarray,
    k: int,
    compute_equilibrium: bool = False,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """Compute M^1, M^2, ..., M^k strictly via repeated matrix multiplication (Sec 2.1).

    When ``compute_equilibrium=True``, solves the homogeneous system ``(A - I)x = 0``
    for ``Nul(A - I)`` using strictly Ch. 1.5 & 2.8 row reduction (zero Ch. 5 concepts).
    """
    if not (1 <= int(k) <= 20):
        raise ValueError(f"Iteration count k must satisfy 1 <= k <= 20, got {k}.")

    M_arr = clean_matrix(np.asarray(M, dtype=np.float64), tol=tol)
    D0 = clean_matrix(np.asarray(initial_vertices, dtype=np.float64), tol=tol)
    if M_arr.ndim != 2 or M_arr.shape[0] != M_arr.shape[1]:
        raise ValueError(f"M must be square, got shape {M_arr.shape}.")
    if D0.ndim != 2 or D0.shape[0] != M_arr.shape[1]:
        raise ValueError(
            f"Incompatible shapes: M is {M_arr.shape}, initial_vertices is {D0.shape}."
        )

    frames: list[dict[str, Any]] = [
        {
            "power": 0,
            "vertices": D0.tolist(),
            "matrix": np.eye(M_arr.shape[0], dtype=np.float64).tolist(),
        }
    ]

    M_pow = np.eye(M_arr.shape[0], dtype=np.float64)
    for step in range(1, int(k) + 1):
        M_pow = clean_matrix(M_arr @ M_pow, tol=tol)
        Dk = apply_transform(M_pow, D0)
        frames.append(
            {
                "power": step,
                "vertices": Dk.tolist(),
                "matrix": M_pow.tolist(),
            }
        )

    # Extract per-vertex trajectory orbits across powers 0..k
    dim = M_arr.shape[0] - 1 if M_arr.shape[0] in (3, 4) else M_arr.shape[0]
    n_verts = D0.shape[1]
    orbits: list[list[list[float]]] = []
    for j in range(n_verts):
        path = [[float(f["vertices"][r][j]) for r in range(dim)] for f in frames]
        orbits.append(path)

    equilibrium: dict[str, Any] | None = None
    if compute_equilibrium:
        # Extract linear block A (nxn) if homogeneous (3x3 or 4x4), else M itself
        if M_arr.shape[0] in (3, 4):
            blocks = partition_homogeneous_matrix(M_arr, tol=tol)
            A = blocks["A"] if blocks["is_affine"] else M_arr
        else:
            A = M_arr
        n = A.shape[0]
        A_minus_I = clean_matrix(A - np.eye(n, dtype=np.float64), tol=tol)
        nul_basis = null_space_basis(A_minus_I, tol=1e-8)
        eq_normalized: list[float] | None = None
        if len(nul_basis) == 1:
            v = nul_basis[0]
            s = float(np.sum(v))
            if abs(s) > 1e-8:
                eq_normalized = clean_matrix(v / s, tol=tol).tolist()

        nul_tex = (
            r"\left\{ " + r",\; ".join(format_vector_latex(v, precision=4) for v in nul_basis) + r" \right\}"
            if nul_basis
            else r"\{\mathbf{0}\}"
        )
        equilibrium = {
            "has_nontrivial_equilibrium": len(nul_basis) > 0,
            "matrix_minus_I_latex": format_matrix_latex(A_minus_I, precision=4),
            "nul_basis": [v.tolist() for v in nul_basis],
            "nul_basis_latex": nul_tex,
            "normalized_steady_state": eq_normalized,
            "normalized_latex": (
                format_vector_latex(np.asarray(eq_normalized), precision=4)
                if eq_normalized is not None
                else None
            ),
            "explanation": (
                "Equilibrium satisfies Mx = x, rewritten strictly as the homogeneous system "
                "(M − I)x = 0 (Lay Sec 1.5, 1.10 & 2.8) — found via Nul(M − I) with zero eigenvalues."
            ),
        }

    return {
        "k": int(k),
        "M_k": M_pow.tolist(),
        "M_k_latex": format_matrix_latex(M_pow, precision=4),
        "frames": frames,
        "orbits": orbits,
        "equilibrium": equilibrium,
    }


def get_migration_preset() -> dict[str, Any]:
    """Lay Sec 1.10 Example 1: City / Suburbs population migration matrix."""
    return {
        "title": "Sec 1.10 Population Migration (City ↔ Suburbs)",
        "description": (
            "Each year 5% of City moves to Suburbs (95% stays) and 3% of Suburbs moves to City "
            "(97% stays). Steady-state equilibrium solves (M − I)x = 0 ⇒ x* = [0.375, 0.625]ᵀ."
        ),
        "matrix_2x2": [[0.95, 0.03], [0.05, 0.97]],
        "step": {
            "type": "custom",
            "label": "Migration M [[0.95, 0.03], [0.05, 0.97]]",
            "params": {"a11": 0.95, "a12": 0.03, "a21": 0.05, "a22": 0.97, "tx": 0.0, "ty": 0.0},
        },
        "recommended_k": 15,
    }


# ===========================================================================
# Sec 1.8: Non-Linear Comparison Maps & Linearity Axiom Verdicts
# ===========================================================================


def evaluate_nonlinear_comparison(
    map_type: str,
    A_lin: np.ndarray | None = None,
    b_shift: list[float] | None = None,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Evaluate a 2D non-linear warp and test Lay Sec 1.8 linearity axioms."""
    A = (
        np.eye(2, dtype=np.float64)
        if A_lin is None
        else np.asarray(A_lin, dtype=np.float64).reshape(2, 2)
    )
    shift = (
        np.array([1.2, 0.8], dtype=np.float64)
        if b_shift is None
        else np.asarray(b_shift, dtype=np.float64).reshape(2)
    )
    if map_type == "raw_shift" and float(np.max(np.abs(shift))) <= tol:
        shift = np.array([1.2, 0.8], dtype=np.float64)

    def apply_map(x1: float, x2: float) -> tuple[float, float]:
        if map_type == "quadratic_y":
            return (x1, x2 * x2)
        if map_type == "abs_y":
            return (x1, abs(x2))
        if map_type == "raw_shift":
            v = A @ np.array([x1, x2], dtype=np.float64) + shift
            return (float(v[0]), float(v[1]))
        raise ValueError(
            f"Unknown non-linear map_type {map_type!r}; expected 'quadratic_y', 'abs_y', or 'raw_shift'."
        )

    formula_map = {
        "quadratic_y": r"T(x_1, x_2) = (x_1,\; x_2^2)",
        "abs_y": r"T(x_1, x_2) = (x_1,\; |x_2|)",
        "raw_shift": rf"T(\mathbf{{x}}) = A\mathbf{{x}} + {format_vector_latex(shift)}",
    }
    label_map = {
        "quadratic_y": "Quadratic Warp (x₁, x₂²)",
        "abs_y": "Absolute Fold (x₁, |x₂|)",
        "raw_shift": "Raw Affine Shift Ax + b (b ≠ 0)",
    }

    # Test vectors (Sec 1.8 axioms)
    u = (1.0, 1.0)
    v = (0.5, -1.5)
    c = -2.0
    u_plus_v = (u[0] + v[0], u[1] + v[1])
    cu = (c * u[0], c * u[1])

    T0 = apply_map(0.0, 0.0)
    Tu = apply_map(*u)
    Tv = apply_map(*v)
    Tu_plus_v = apply_map(*u_plus_v)
    Tu_add_Tv = (Tu[0] + Tv[0], Tu[1] + Tv[1])
    Tcu = apply_map(*cu)
    cTu = (c * Tu[0], c * Tu[1])

    preserves_origin = max(abs(T0[0]), abs(T0[1])) <= tol
    preserves_additivity = (
        max(abs(Tu_plus_v[0] - Tu_add_Tv[0]), abs(Tu_plus_v[1] - Tu_add_Tv[1])) <= tol
    )
    preserves_scaling = max(abs(Tcu[0] - cTu[0]), abs(Tcu[1] - cTu[1])) <= tol

    # Parametric line segment (1-t)p + tq (Lay Sec 1.8 Ex. 27)
    seg_p = (-1.5, -1.2)
    seg_q = (1.5, 1.2)
    n_seg = 25
    segment_original: list[list[float]] = []
    segment_mapped: list[list[float]] = []
    for i in range(n_seg):
        t = i / (n_seg - 1)
        px = (1.0 - t) * seg_p[0] + t * seg_q[0]
        py = (1.0 - t) * seg_p[1] + t * seg_q[1]
        segment_original.append([px, py])
        mx, my = apply_map(px, py)
        segment_mapped.append([mx, my])

    # Check collinearity of mapped segment with its endpoints using parametric interpolation
    p0 = segment_mapped[0]
    p1 = segment_mapped[-1]
    max_seg_dev = 0.0
    for i in range(n_seg):
        t = i / (n_seg - 1)
        exp_x = (1.0 - t) * p0[0] + t * p1[0]
        exp_y = (1.0 - t) * p0[1] + t * p1[1]
        dev = max(abs(segment_mapped[i][0] - exp_x), abs(segment_mapped[i][1] - exp_y))
        max_seg_dev = max(max_seg_dev, dev)
    preserves_segments = max_seg_dev <= 1e-6

    # Warped grid polylines on [-3, 3]^2
    grid_lines: list[list[list[float]]] = []
    samples = np.linspace(-3.0, 3.0, 25)
    for c_val in range(-3, 4):
        v_line = [list(apply_map(float(c_val), float(y))) for y in samples]
        h_line = [list(apply_map(float(x), float(c_val))) for x in samples]
        grid_lines.append(v_line)
        grid_lines.append(h_line)

    return {
        "map_type": map_type,
        "label": label_map[map_type],
        "formula_latex": formula_map[map_type],
        "preserves_origin": preserves_origin,
        "preserves_additivity": preserves_additivity,
        "preserves_scaling": preserves_scaling,
        "preserves_segments": preserves_segments,
        "is_linear": bool(preserves_origin and preserves_additivity and preserves_scaling),
        "origin_image": list(T0),
        "u": list(u),
        "v": list(v),
        "u_plus_v": list(u_plus_v),
        "T_u": list(Tu),
        "T_v": list(Tv),
        "T_u_plus_v": list(Tu_plus_v),
        "T_u_add_T_v": list(Tu_add_Tv),
        "scalar_c": c,
        "T_cu": list(Tcu),
        "c_T_u": list(cTu),
        "segment_original": segment_original,
        "segment_mapped": segment_mapped,
        "grid_lines": grid_lines,
    }
