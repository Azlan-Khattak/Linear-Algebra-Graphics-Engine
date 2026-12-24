"""2D (3x3) and 3D (4x4) Homogeneous Transformation Matrices & Perspective Projection.

Academic Scope (Lay, Lay, & McDonald, 5th Ed., Chapters 1 & 2):
    - Sec 1.8-1.9: Standard geometric transformations in R^2 (rotations,
      reflections, contractions/expansions, shears, projections).
    - Sec 2.1: Composition of linear transformations M = A_k ... A_2 A_1 and
      non-commutativity (AB != BA).
    - Sec 2.2: Inverse transformations and the Shoes-and-Socks property
      (A_k ... A_1)^-1 = A_1^-1 ... A_k^-1.
    - Sec 2.4: Partitioned (block) matrix form [[A, b], [0^T, 1]].
    - Sec 2.7: Homogeneous coordinates ([x, y, 1]^T in R^3, [x, y, z, 1]^T in R^4),
      composite 2D/3D transforms, and 3D perspective projection onto the
      xy-plane (z = 0) from a viewer at (0, 0, d).

Constraint:
    Zero calls to ``numpy.linalg`` or ``scipy.linalg``. Zero Chapter 3+ concepts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .la_core import DEFAULT_TOL, clean_matrix, matrix_inverse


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


def identity_2d() -> np.ndarray:
    """3x3 identity matrix in 2D homogeneous coordinates."""
    return np.eye(3, dtype=np.float64)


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
    """2D reflection matrix (Sec 1.9 Table 1).

    Supported modes:
        - ``"x_axis"``: reflection across the x1-axis
        - ``"y_axis"``: reflection across the x2-axis
        - ``"y_eq_x"``: reflection across line x2 = x1
        - ``"y_eq_neg_x"``: reflection across line x2 = -x1
        - ``"origin"``: reflection through the origin
        - ``"line_angle"``: reflection across line through origin at angle_deg
          (composed as R(theta) * Ref_x * R(-theta))
    """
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
    """2D singular projection matrix (Sec 1.9 Table 4 — rank 1 collapse).

    Supported modes:
        - ``"x_axis"``: projection onto x1-axis
        - ``"y_axis"``: projection onto x2-axis
        - ``"line_angle"``: projection onto line through origin at angle_deg,
          constructed via composition R(theta) * P_x * R(-theta) (Sec 1.9 & 2.1).
        - ``"origin"``: zero linear map (rank 0 collapse onto origin)
    """
    if mode == "x_axis":
        M = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        return clean_matrix(M)
    if mode == "y_axis":
        M = np.array(
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        return clean_matrix(M)
    if mode == "line_angle":
        return clean_matrix(
            rotation_2d(angle_deg) @ projection_2d("x_axis") @ rotation_2d(-angle_deg)
        )
    if mode == "origin":
        M = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        return clean_matrix(M)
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


def identity_3d() -> np.ndarray:
    """4x4 identity matrix in 3D homogeneous coordinates."""
    return np.eye(4, dtype=np.float64)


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
    """3D singular projection matrix illustrating geometric rank collapse.

    - ``"xy_plane"``, ``"xz_plane"``, ``"yz_plane"``: Rank 2 (nullity 1)
    - ``"x_axis"``, ``"y_axis"``, ``"z_axis"``: Rank 1 (nullity 2)
    - ``"origin"``: Rank 0 (nullity 3)
    """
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
# Sec 2.7: 3D Perspective Projection onto z = 0 from Viewer at (0, 0, d)
# ===========================================================================


def perspective_projection_matrix(d: float) -> np.ndarray:
    """Return the exact Lay Sec 2.7 4x4 perspective projection matrix.

    Projects 3D points onto the xy-plane (z = 0) from a viewer / center of
    projection located at (0, 0, d) with d > 0:

        P = [[1, 0,    0, 0],
             [0, 1,    0, 0],
             [0, 0,    0, 0],
             [0, 0, -1/d, 1]]

    For a homogeneous point [x, y, z, 1]^T, P v = [x, y, 0, 1 - z/d]^T,
    whose Cartesian image is (x / (1 - z/d), y / (1 - z/d), 0).
    """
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
    """Apply Lay Sec 2.7 perspective projection to a 4xV homogeneous data matrix.

    Returns:
        Dictionary containing:
          - ``P``: 4x4 perspective projection matrix
          - ``raw_homogeneous``: ``P @ D_hom`` before division by w = 1 - z/d
          - ``w_factors``: 1D array of 4th homogeneous coordinates (1 - z/d)
          - ``projected_hom``: dehomogenized 4xV matrix on z = 0 (NaN for vertices
            at or behind the viewer plane z >= d)
          - ``projected_2d``: 2xV array of (x*, y*) screen coordinates
          - ``invalid_vertex_indices``: list of vertex indices with z >= d - tol
          - ``all_valid``: bool indicating all vertices lie strictly in front of eye
    """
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

    # Clean valid entries without altering NaNs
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
    """Compose [T_1, T_2, ..., T_k] into M = A_k ... A_2 A_1 (Sec 2.1, 2.7).

    Applying M to a data matrix D applies T_1 first, then T_2, ..., then T_k:
        M D = A_k (... (A_2 (A_1 D)) ...)
    """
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
    # Normalize homogeneous coordinate w if any column has w != 1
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


def interpolate_vertices(D_start: np.ndarray, D_end: np.ndarray, t: float) -> np.ndarray:
    """Linearly interpolate vertex data matrices for smooth visual preview."""
    t_clamped = max(0.0, min(1.0, float(t)))
    return clean_matrix((1.0 - t_clamped) * D_start + t_clamped * D_end)


def verify_inverse_undo(
    M: np.ndarray,
    D_hom: np.ndarray,
    steps: list[TransformStep] | None = None,
) -> dict[str, Any]:
    """Attempt to invert M via [M | I] ~ [I | M^-1] and recover D from M D (Sec 2.2).

    Also checks the Shoes-and-Socks Theorem (Sec 2.2 Theorem 6b):
        (A_k ... A_1)^-1 = A_1^-1 ... A_k^-1
    when individual pipeline steps are supplied.
    """
    inv_res = matrix_inverse(M)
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

    # Check Shoes-and-Socks Theorem: (A_k ... A_1)^-1 = A_1^-1 ... A_k^-1
    shoes_verified = False
    shoes_mat: np.ndarray | None = None
    if steps:
        inv_steps: list[np.ndarray] = []
        all_steps_inv = True
        for st in steps:
            r = matrix_inverse(st.matrix)
            if not r.is_invertible or r.inverse is None:
                all_steps_inv = False
                break
            inv_steps.append(r.inverse)
        if all_steps_inv and inv_steps:
            # Multiply A_1^-1 @ A_2^-1 @ ... @ A_k^-1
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
# Textbook & Viva Demonstration Presets (Lay Ch. 1 & 2)
# ===========================================================================


def get_viva_presets(dim: int) -> dict[str, dict[str, Any]]:
    """Return curated Lay Ch. 1-2 demonstration presets for 2D or 3D."""
    if dim == 2:
        return {
            "Lay Sec 2.7: Italicize Letter N (Shear + Scale)": {
                "shape": "Lay's Letter N (Sec 2.7)",
                "description": (
                    "Classic Lay Sec 2.7 Example 1-2: horizontal shear (italicize) "
                    "followed by horizontal contraction and translation."
                ),
                "steps": [
                    TransformStep(
                        "shear", "Shear (kx=0.35, ky=0)", shear_2d(0.35, 0.0), 2,
                        {"kx": 0.35, "ky": 0.0},
                    ),
                    TransformStep(
                        "scale", "Scale (sx=0.85, sy=1.0)", scaling_2d(0.85, 1.0), 2,
                        {"sx": 0.85, "sy": 1.0},
                    ),
                    TransformStep(
                        "translate", "Translate (tx=1.5, ty=0.5)", translation_2d(1.5, 0.5), 2,
                        {"tx": 1.5, "ty": 0.5},
                    ),
                ],
            },
            "Non-Commutativity: Rotate 90° then Translate (3, 0)": {
                "shape": "Asymmetric House",
                "description": (
                    "Demonstrates AB != BA (Sec 2.1): rotating first then translating "
                    "gives a very different image than translating first then rotating."
                ),
                "steps": [
                    TransformStep(
                        "rotate", "Rotate 90°", rotation_2d(90.0), 2, {"angle": 90.0}
                    ),
                    TransformStep(
                        "translate", "Translate (tx=3, ty=0)", translation_2d(3.0, 0.0), 2,
                        {"tx": 3.0, "ty": 0.0},
                    ),
                ],
            },
            "Rank Collapse (Rank 1): Project onto 35° Line": {
                "shape": "Asymmetric House",
                "description": (
                    "Singular transformation (Sec 1.9, 2.3, 2.8-2.9): rank(A)=1, "
                    "nullity(A)=1. The 2D house collapses onto the 1D line Col A, "
                    "while Nul A collapses to (0, 0). IMT fails—no inverse exists!"
                ),
                "steps": [
                    TransformStep(
                        "project", "Project onto 35° Line", projection_2d("line_angle", 35.0), 2,
                        {"mode": "line_angle", "angle": 35.0},
                    ),
                ],
            },
            "Shear + Reflection (Invertible, Non-Commutative)": {
                "shape": "Unit Square",
                "description": (
                    "Shows how columns of A map standard basis vectors e1, e2 "
                    "(Sec 1.9 Thm 10) and remains invertible with rank 2."
                ),
                "steps": [
                    TransformStep(
                        "shear", "Shear (kx=1.0, ky=0)", shear_2d(1.0, 0.0), 2,
                        {"kx": 1.0, "ky": 0.0},
                    ),
                    TransformStep(
                        "reflect", "Reflect across y = x", reflection_2d("y_eq_x"), 2,
                        {"mode": "y_eq_x"},
                    ),
                ],
            },
        }

    return {
        "3D Composite: Rotate Y (35°) + Rotate X (20°) + Translate": {
            "shape": "3D House (Lay Sec 2.7)",
            "description": (
                "Full-rank 3D rigid motion + translation in 4x4 homogeneous "
                "coordinates (Sec 2.4 & 2.7). Completely reversible via M^-1."
            ),
            "steps": [
                TransformStep(
                    "rotate_y", "Rotate Y 35°", rotation_3d_y(35.0), 3, {"angle": 35.0}
                ),
                TransformStep(
                    "rotate_x", "Rotate X 20°", rotation_3d_x(20.0), 3, {"angle": 20.0}
                ),
                TransformStep(
                    "translate", "Translate (1.5, 0.5, -1.0)", translation_3d(1.5, 0.5, -1.0), 3,
                    {"tx": 1.5, "ty": 0.5, "tz": -1.0},
                ),
            ],
        },
        "3D Non-Commutativity: Rotate X 90° then Rotate Y 90°": {
            "shape": "3D L-Block (Asymmetric)",
            "description": (
                "In 3D, even pure rotations about different axes do not commute "
                "(R_y R_x != R_x R_y, Sec 2.1)."
            ),
            "steps": [
                TransformStep(
                    "rotate_x", "Rotate X 90°", rotation_3d_x(90.0), 3, {"angle": 90.0}
                ),
                TransformStep(
                    "rotate_y", "Rotate Y 90°", rotation_3d_y(90.0), 3, {"angle": 90.0}
                ),
            ],
        },
        "3D Rank Collapse (Rank 2): Flatten onto xy-Plane": {
            "shape": "3D House (Lay Sec 2.7)",
            "description": (
                "Rank-2 singular projection: rank(A)=2, nullity(A)=1. "
                "The 3D house flattens into a 2D shadow on Col A (xy-plane), "
                "and the entire z-axis (Nul A) collapses to (0, 0, 0)."
            ),
            "steps": [
                TransformStep(
                    "rotate_y", "Rotate Y 30°", rotation_3d_y(30.0), 3, {"angle": 30.0}
                ),
                TransformStep(
                    "project", "Project onto xy-plane", projection_3d("xy_plane"), 3,
                    {"target": "xy_plane"},
                ),
            ],
        },
        "3D Severe Collapse (Rank 1): Collapse onto x-Axis": {
            "shape": "Centered Cube",
            "description": (
                "Rank-1 singular map: rank(A)=1, nullity(A)=2. "
                "The entire 3D cube collapses onto the 1D x-axis (Col A), "
                "while the 2D yz-plane (Nul A) collapses to the origin."
            ),
            "steps": [
                TransformStep(
                    "project", "Project onto x-axis", projection_3d("x_axis"), 3,
                    {"target": "x_axis"},
                ),
            ],
        },
    }
