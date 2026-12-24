"""2D and 3D Geometric Wireframe Data Matrices D and Custom Shape Parsers.

Academic Scope (Lay, Lay, & McDonald, 5th Ed., Sec 2.7):
    Every geometric object is represented as an Object Data Matrix D whose
    columns are the homogeneous coordinate vectors of its vertices:
      - 2D objects: D has shape (3, V), column j is [x_j, y_j, 1]^T in R^3.
      - 3D objects: D has shape (4, V), column j is [x_j, y_j, z_j, 1]^T in R^4.
    Wireframe connectivity is stored as an edge list of (u, v) column indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .la_core import DEFAULT_TOL, clean_matrix


@dataclass
class ShapeObject:
    """Wireframe geometric object backed by homogeneous data matrix D."""

    name: str
    dim: int  # 2 or 3
    vertices: np.ndarray  # Homogeneous data matrix D: (3, V) or (4, V)
    edges: list[tuple[int, int]]
    vertex_labels: list[str]
    description: str = ""
    faces: list[list[int]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Homogeneous Coordinate Conversion Helpers (Sec 2.7)
# ---------------------------------------------------------------------------


def to_homogeneous(coords: np.ndarray) -> np.ndarray:
    """Convert a (dim, V) Cartesian coordinate matrix to ((dim+1), V) homogeneous D."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] not in (2, 3):
        raise ValueError(
            f"Expected Cartesian coordinate matrix of shape (2, V) or (3, V), got {arr.shape}."
        )
    ones = np.ones((1, arr.shape[1]), dtype=np.float64)
    return clean_matrix(np.vstack([arr, ones]))


def from_homogeneous(D_hom: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Dehomogenize a ((dim+1), V) matrix into (dim, V) Cartesian coordinates."""
    arr = np.asarray(D_hom, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] not in (3, 4):
        raise ValueError(
            f"Expected homogeneous matrix of shape (3, V) or (4, V), got {arr.shape}."
        )
    w = arr[-1, :]
    out = np.full((arr.shape[0] - 1, arr.shape[1]), np.nan, dtype=np.float64)
    for j in range(arr.shape[1]):
        if not np.isnan(w[j]) and abs(w[j]) > tol:
            out[:, j] = arr[:-1, j] / w[j]
    valid = ~np.isnan(out)
    out[valid & (np.abs(out) < DEFAULT_TOL)] = 0.0
    return out


# ---------------------------------------------------------------------------
# Built-in 2D Shapes
# ---------------------------------------------------------------------------


def _closed_polygon_edges(n_verts: int) -> list[tuple[int, int]]:
    return [(i, (i + 1) % n_verts) for i in range(n_verts)]


def make_lay_letter_n() -> ShapeObject:
    """Classic block letter 'N' inspired by Lay Sec 2.7 Fig. 1 & Example 1."""
    pts = [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.5, 2.7),
        (2.5, 0.0),
        (3.0, 0.0),
        (3.0, 4.0),
        (2.5, 4.0),
        (2.5, 1.3),
        (0.5, 4.0),
        (0.0, 4.0),
    ]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="Lay's Letter N (Sec 2.7)",
        dim=2,
        vertices=to_homogeneous(coords),
        edges=_closed_polygon_edges(len(pts)),
        vertex_labels=[f"v{i + 1}" for i in range(len(pts))],
        description=(
            "10-vertex block letter 'N' directly modeled on Lay Sec 2.7 Example 1 "
            "(Computer Graphics data matrix D)."
        ),
    )


def make_unit_square() -> ShapeObject:
    """Unit square [0, 1] x [0, 1] showcasing images of e1 and e2 (Sec 1.9)."""
    pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="Unit Square",
        dim=2,
        vertices=to_homogeneous(coords),
        edges=_closed_polygon_edges(len(pts)),
        vertex_labels=["O(0,0)", "e1(1,0)", "e1+e2(1,1)", "e2(0,1)"],
        description=(
            "Standard unit square [0, 1]^2. Its transformed edges from the origin "
            "directly visualize the columns of linear block A (Sec 1.9 Thm 10)."
        ),
    )


def make_asymmetric_house_2d() -> ShapeObject:
    """2D house with off-center chimney and door so orientation is unmistakable."""
    pts = [
        (0.0, 0.0),   # 0: bottom-left
        (2.0, 0.0),   # 1: bottom-right
        (2.0, 1.5),   # 2: right eaves
        (1.6, 1.9),   # 3: chimney base right
        (1.6, 2.5),   # 4: chimney top right
        (1.3, 2.5),   # 5: chimney top left
        (1.3, 2.2),   # 6: chimney base left
        (1.0, 2.5),   # 7: roof apex
        (0.0, 1.5),   # 8: left eaves
        (0.35, 0.0),  # 9: door bottom-left
        (0.35, 0.8),  # 10: door top-left
        (0.85, 0.8),  # 11: door top-right
        (0.85, 0.0),  # 12: door bottom-right
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 0),
        (8, 2),  # roofline beam
        (9, 10), (10, 11), (11, 12),  # doorway
    ]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="Asymmetric House",
        dim=2,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=[f"v{i + 1}" for i in range(len(pts))],
        description=(
            "Asymmetric 2D house with chimney and doorway — makes reflections, "
            "rotations, and non-commutativity (AB != BA) visually unmistakable."
        ),
    )


def make_right_triangle_2d() -> ShapeObject:
    """Clean 3-vertex right triangle."""
    pts = [(0.0, 0.0), (2.5, 0.0), (0.0, 1.5)]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="Right Triangle",
        dim=2,
        vertices=to_homogeneous(coords),
        edges=_closed_polygon_edges(len(pts)),
        vertex_labels=["A(0,0)", "B(2.5,0)", "C(0,1.5)"],
        description="Compact 3-vertex right triangle for inspecting small 3x3 data matrices D.",
    )


def make_arrow_2d() -> ShapeObject:
    """Directional 2D arrow pointing along +x."""
    pts = [
        (0.0, -0.35),
        (1.6, -0.35),
        (1.6, -0.85),
        (2.6, 0.0),
        (1.6, 0.85),
        (1.6, 0.35),
        (0.0, 0.35),
    ]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="2D Arrow",
        dim=2,
        vertices=to_homogeneous(coords),
        edges=_closed_polygon_edges(len(pts)),
        vertex_labels=[f"v{i + 1}" for i in range(len(pts))],
        description="Directional arrow ideal for tracking heading under rotations and shears.",
    )


# ---------------------------------------------------------------------------
# Built-in 3D Shapes
# ---------------------------------------------------------------------------


def make_house_3d() -> ShapeObject:
    """Classic 3D wireframe house with pitched roof (Lay Sec 2.7 style)."""
    # Positioned with x in [-1, 1], y in [-1, 1.8], z in [-1.5, 1.5]
    pts = [
        # Front face (z = +1.5): indices 0..4
        (-1.0, -1.0, 1.5),   # 0: front-bottom-left
        (1.0, -1.0, 1.5),    # 1: front-bottom-right
        (1.0, 0.8, 1.5),     # 2: front-top-right
        (0.0, 1.8, 1.5),     # 3: front-roof-peak
        (-1.0, 0.8, 1.5),    # 4: front-top-left
        # Back face (z = -1.5): indices 5..9
        (-1.0, -1.0, -1.5),  # 5: back-bottom-left
        (1.0, -1.0, -1.5),   # 6: back-bottom-right
        (1.0, 0.8, -1.5),    # 7: back-top-right
        (0.0, 1.8, -1.5),    # 8: back-roof-peak
        (-1.0, 0.8, -1.5),   # 9: back-top-left
        # Front door accent (z = +1.5): indices 10..13
        (-0.3, -1.0, 1.5),   # 10
        (-0.3, 0.0, 1.5),    # 11
        (0.3, 0.0, 1.5),     # 12
        (0.3, -1.0, 1.5),    # 13
    ]
    edges = [
        # Front polygon
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        # Back polygon
        (5, 6), (6, 7), (7, 8), (8, 9), (9, 5),
        # Connecting depth ribs
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
        # Front doorway
        (10, 11), (11, 12), (12, 13),
    ]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="3D House (Lay Sec 2.7)",
        dim=3,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=[f"v{i + 1}" for i in range(len(pts))],
        description=(
            "14-vertex 3D wireframe house with pitched roof and front doorway "
            "(inspired by Lay Sec 2.7 3D graphics & perspective examples)."
        ),
    )


def make_centered_cube() -> ShapeObject:
    """3D cube centered at the origin with side length 2 ([-1, 1]^3)."""
    pts = [
        (-1.0, -1.0, -1.0),  # 0
        (1.0, -1.0, -1.0),   # 1
        (1.0, 1.0, -1.0),    # 2
        (-1.0, 1.0, -1.0),   # 3
        (-1.0, -1.0, 1.0),   # 4
        (1.0, -1.0, 1.0),    # 5
        (1.0, 1.0, 1.0),     # 6
        (-1.0, 1.0, 1.0),    # 7
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # back face
        (4, 5), (5, 6), (6, 7), (7, 4),  # front face
        (0, 4), (1, 5), (2, 6), (3, 7),  # connecting edges
    ]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="Centered Cube",
        dim=3,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=[f"v{i + 1}" for i in range(len(pts))],
        description="Origin-centered cube [-1, 1]^3 ideal for 3D rotations and perspective foreshortening.",
    )


def make_unit_cube_3d() -> ShapeObject:
    """Unit cube [0, 1]^3 anchored at the origin along e1, e2, e3."""
    pts = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="Unit Cube [0,1]^3",
        dim=3,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=["O", "e1", "e1+e2", "e2", "e3", "e1+e3", "e1+e2+e3", "e2+e3"],
        description="Unit cube spanned by standard basis vectors e1, e2, e3.",
    )


def make_square_pyramid_3d() -> ShapeObject:
    """5-vertex 3D square pyramid."""
    pts = [
        (-1.0, -1.0, -1.0),  # 0: base
        (1.0, -1.0, -1.0),   # 1
        (1.0, -1.0, 1.0),    # 2
        (-1.0, -1.0, 1.0),   # 3
        (0.0, 1.4, 0.0),     # 4: apex
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (0, 4), (1, 4), (2, 4), (3, 4),
    ]
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="Square Pyramid",
        dim=3,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=["b1", "b2", "b3", "b4", "apex"],
        description="5-vertex 3D pyramid with square base and elevated apex.",
    )


def make_l_block_3d() -> ShapeObject:
    """Asymmetric 3D L-shaped block so 3D non-commutativity R_x R_y != R_y R_x pops visually."""
    # Front L-profile at z = +0.5 (indices 0..5), Back L-profile at z = -0.5 (indices 6..11)
    profile = [
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 0.7),
        (0.7, 0.7),
        (0.7, 2.2),
        (0.0, 2.2),
    ]
    pts = [(x, y, 0.5) for x, y in profile] + [(x, y, -0.5) for x, y in profile]
    edges = (
        [(i, (i + 1) % 6) for i in range(6)]
        + [(6 + i, 6 + ((i + 1) % 6)) for i in range(6)]
        + [(i, 6 + i) for i in range(6)]
    )
    coords = np.array(pts, dtype=np.float64).T
    return ShapeObject(
        name="3D L-Block (Asymmetric)",
        dim=3,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=[f"v{i + 1}" for i in range(len(pts))],
        description=(
            "Asymmetric 12-vertex 3D L-prism designed to highlight non-commutative "
            "3D rotations and reflections."
        ),
    )


# ---------------------------------------------------------------------------
# Shape Catalog & Custom Polygon Parser
# ---------------------------------------------------------------------------


def get_builtin_shapes(dim: int) -> dict[str, ShapeObject]:
    """Return dictionary of built-in shapes for dim=2 or dim=3."""
    if dim == 2:
        objs = [
            make_lay_letter_n(),
            make_asymmetric_house_2d(),
            make_unit_square(),
            make_right_triangle_2d(),
            make_arrow_2d(),
        ]
    elif dim == 3:
        objs = [
            make_house_3d(),
            make_centered_cube(),
            make_unit_cube_3d(),
            make_square_pyramid_3d(),
            make_l_block_3d(),
        ]
    else:
        raise ValueError(f"Unsupported dimension {dim}; expected 2 or 3.")
    return {obj.name: obj for obj in objs}


def parse_custom_polygon(
    text: str,
    closed: bool = True,
    name: str = "Custom 2D Polygon",
) -> ShapeObject:
    """Parse user-entered 2D vertices into a ShapeObject.

    Accepts semicolon-separated or newline-separated ``x, y`` pairs, e.g.:
        ``0,0; 2,0; 2,1; 1,2; 0,1``
    or one ``x, y`` pair per line. Optional parentheses ``(x, y)`` are allowed.
    """
    if not text or not text.strip():
        raise ValueError("Please enter at least 2 vertices formatted as 'x, y'.")

    raw_tokens = [tok.strip() for tok in text.replace("\n", ";").split(";") if tok.strip()]
    points: list[tuple[float, float]] = []

    for idx, token in enumerate(raw_tokens, start=1):
        cleaned = token.strip("()[] ")
        parts = [p.strip() for p in cleaned.split(",") if p.strip() != ""]
        if len(parts) != 2:
            # Allow whitespace separation if no comma was given
            parts = cleaned.split()
        if len(parts) != 2:
            raise ValueError(
                f"Vertex #{idx} ({token!r}) could not be parsed. Expected 'x, y'."
            )
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Vertex #{idx} ({token!r}) contains non-numeric coordinates."
            ) from exc
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError(f"Vertex #{idx} contains non-finite coordinates.")
        points.append((x, y))

    if len(points) < 2:
        raise ValueError("A custom polygon requires at least 2 vertices.")

    coords = np.array(points, dtype=np.float64).T
    n_verts = len(points)
    edges = (
        _closed_polygon_edges(n_verts)
        if (closed and n_verts >= 3)
        else [(i, i + 1) for i in range(n_verts - 1)]
    )

    return ShapeObject(
        name=name,
        dim=2,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=[f"p{i + 1}" for i in range(n_verts)],
        description=f"User-defined 2D shape with {n_verts} vertices.",
    )


def build_wireframe_segments_2d(
    D_hom: np.ndarray,
    edges: list[tuple[int, int]],
) -> tuple[list[float | None], list[float | None]]:
    """Build Plotly-ready x, y coordinate lists with None separators per edge."""
    coords = from_homogeneous(D_hom)
    xs: list[float | None] = []
    ys: list[float | None] = []
    for u, v in edges:
        x1, y1 = float(coords[0, u]), float(coords[1, u])
        x2, y2 = float(coords[0, v]), float(coords[1, v])
        if np.isnan(x1) or np.isnan(y1) or np.isnan(x2) or np.isnan(y2):
            continue
        xs.extend([x1, x2, None])
        ys.extend([y1, y2, None])
    return xs, ys


def build_wireframe_segments_3d(
    D_hom: np.ndarray,
    edges: list[tuple[int, int]],
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Build Plotly-ready x, y, z coordinate lists with None separators per edge."""
    coords = from_homogeneous(D_hom)
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for u, v in edges:
        p1 = coords[:, u]
        p2 = coords[:, v]
        if np.any(np.isnan(p1)) or np.any(np.isnan(p2)):
            continue
        xs.extend([float(p1[0]), float(p2[0]), None])
        ys.extend([float(p1[1]), float(p2[1]), None])
        zs.extend([float(p1[2]), float(p2[2]), None])
    return xs, ys, zs
