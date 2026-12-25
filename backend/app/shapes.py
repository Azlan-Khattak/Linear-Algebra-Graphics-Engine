"""2D and 3D Geometric Wireframe Data Matrices D and Custom/SVG/OBJ Parsers.

Academic Scope (Lay, Lay, & McDonald, 5th Ed., Sec 2.7):
    Every geometric object is represented as an Object Data Matrix D whose
    columns are the homogeneous coordinate vectors of its vertices:
      - 2D objects: D has shape (3, V), column j is [x_j, y_j, 1]^T in R^3.
      - 3D objects: D has shape (4, V), column j is [x_j, y_j, z_j, 1]^T in R^4.
    Wireframe connectivity is stored as an edge list of (u, v) column indices.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 1.5),
        (1.6, 1.9),
        (1.6, 2.5),
        (1.3, 2.5),
        (1.3, 2.2),
        (1.0, 2.5),
        (0.0, 1.5),
        (0.35, 0.0),
        (0.35, 0.8),
        (0.85, 0.8),
        (0.85, 0.0),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 0),
        (8, 2),
        (9, 10), (10, 11), (11, 12),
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
    pts = [
        (-1.0, -1.0, 1.5),
        (1.0, -1.0, 1.5),
        (1.0, 0.8, 1.5),
        (0.0, 1.8, 1.5),
        (-1.0, 0.8, 1.5),
        (-1.0, -1.0, -1.5),
        (1.0, -1.0, -1.5),
        (1.0, 0.8, -1.5),
        (0.0, 1.8, -1.5),
        (-1.0, 0.8, -1.5),
        (-0.3, -1.0, 1.5),
        (-0.3, 0.0, 1.5),
        (0.3, 0.0, 1.5),
        (0.3, -1.0, 1.5),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        (5, 6), (6, 7), (7, 8), (8, 9), (9, 5),
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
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
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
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
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, -1.0, 1.0),
        (-1.0, -1.0, 1.0),
        (0.0, 1.4, 0.0),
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
# Shape Catalog & Custom / SVG / OBJ Parsers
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
    """Parse user-entered 2D vertices into a ShapeObject."""
    if not text or not text.strip():
        raise ValueError("Please enter at least 2 vertices formatted as 'x, y'.")

    raw_tokens = [tok.strip() for tok in text.replace("\n", ";").split(";") if tok.strip()]
    points: list[tuple[float, float]] = []

    for idx, token in enumerate(raw_tokens, start=1):
        cleaned = token.strip("()[] ")
        parts = [p.strip() for p in cleaned.split(",") if p.strip() != ""]
        if len(parts) != 2:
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


_SVG_TOKEN_RE = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _parse_svg_d_string(d_str: str) -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    """Parse an SVG path `d` attribute into 2D vertices and wireframe edges."""
    tokens = _SVG_TOKEN_RE.findall(d_str)
    pts: list[tuple[float, float]] = []
    edges: list[tuple[int, int]] = []

    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    subpath_start_idx: int | None = None
    prev_idx: int | None = None

    def _add_pt(x: float, y: float, connect: bool) -> int:
        nonlocal prev_idx
        new_i = len(pts)
        pts.append((x, y))
        if connect and prev_idx is not None:
            edges.append((prev_idx, new_i))
        prev_idx = new_i
        return new_i

    def _next_num() -> float:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError("Unexpected end of SVG path data.")
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < len(tokens):
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
        elif not cmd:
            raise ValueError(f"Expected SVG path command before {tok!r}.")

        if cmd in ("M", "m"):
            x, y = _next_num(), _next_num()
            if cmd == "m":
                x, y = cx + x, cy + y
            cx, cy = x, y
            subpath_start_idx = _add_pt(cx, cy, connect=False)
            # Subsequent implicit coordinates after M/m are treated as L/l
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = _next_num(), _next_num()
            if cmd == "l":
                x, y = cx + x, cy + y
            cx, cy = x, y
            _add_pt(cx, cy, connect=True)
        elif cmd in ("H", "h"):
            x = _next_num()
            cx = cx + x if cmd == "h" else x
            _add_pt(cx, cy, connect=True)
        elif cmd in ("V", "v"):
            y = _next_num()
            cy = cy + y if cmd == "v" else y
            _add_pt(cx, cy, connect=True)
        elif cmd in ("Q", "q"):
            x1, y1 = _next_num(), _next_num()
            x2, y2 = _next_num(), _next_num()
            if cmd == "q":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
            p0x, p0y = cx, cy
            for step in range(1, 7):
                t = step / 6.0
                mt = 1.0 - t
                px = mt * mt * p0x + 2 * mt * t * x1 + t * t * x2
                py = mt * mt * p0y + 2 * mt * t * y1 + t * t * y2
                _add_pt(px, py, connect=True)
            cx, cy = x2, y2
        elif cmd in ("C", "c"):
            x1, y1 = _next_num(), _next_num()
            x2, y2 = _next_num(), _next_num()
            x3, y3 = _next_num(), _next_num()
            if cmd == "c":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x3, y3 = cx + x3, cy + y3
            p0x, p0y = cx, cy
            for step in range(1, 9):
                t = step / 8.0
                mt = 1.0 - t
                px = (mt**3) * p0x + 3 * (mt**2) * t * x1 + 3 * mt * (t**2) * x2 + (t**3) * x3
                py = (mt**3) * p0y + 3 * (mt**2) * t * y1 + 3 * mt * (t**2) * y2 + (t**3) * y3
                _add_pt(px, py, connect=True)
            cx, cy = x3, y3
        elif cmd in ("Z", "z"):
            if subpath_start_idx is not None and prev_idx is not None and prev_idx != subpath_start_idx:
                edges.append((prev_idx, subpath_start_idx))
                cx, cy = pts[subpath_start_idx]
                prev_idx = subpath_start_idx
            cmd = ""
        else:
            raise ValueError(f"Unsupported SVG path command {cmd!r}.")

    return pts, edges


def parse_svg_path(
    svg_text: str,
    name: str = "Imported SVG Shape",
    normalize: bool = True,
) -> ShapeObject:
    """Parse 2D wireframe from SVG markup (<path>, <polygon>, <polyline>) or bare path `d` string."""
    if not svg_text or not svg_text.strip():
        raise ValueError("SVG input is empty.")

    raw = svg_text.strip()
    all_pts: list[tuple[float, float]] = []
    all_edges: list[tuple[int, int]] = []

    path_matches = re.findall(r'\bd\s*=\s*["\']([^"\']+)["\']', raw)
    poly_matches = re.findall(r'<(polygon|polyline)[^>]*\bpoints\s*=\s*["\']([^"\']+)["\']', raw, flags=re.IGNORECASE)

    if path_matches or poly_matches:
        for d_str in path_matches:
            pts, edges = _parse_svg_d_string(d_str)
            offset = len(all_pts)
            all_pts.extend(pts)
            all_edges.extend((u + offset, v + offset) for u, v in edges)

        for tag, pts_str in poly_matches:
            nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", pts_str)]
            if len(nums) >= 4:
                offset = len(all_pts)
                pairs = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
                all_pts.extend(pairs)
                n_p = len(pairs)
                for i in range(n_p - 1):
                    all_edges.append((offset + i, offset + i + 1))
                if tag.lower() == "polygon" and n_p >= 3:
                    all_edges.append((offset + n_p - 1, offset))
    else:
        # Treat as raw SVG path `d` string
        all_pts, all_edges = _parse_svg_d_string(raw)

    if len(all_pts) < 2 or not all_edges:
        raise ValueError("Could not extract a valid 2D wireframe from the provided SVG data.")

    coords = np.array(all_pts, dtype=np.float64).T
    # Flip SVG y-down coordinates to standard mathematical y-up coordinates
    coords[1, :] = -coords[1, :]

    if normalize:
        center = 0.5 * (np.min(coords, axis=1, keepdims=True) + np.max(coords, axis=1, keepdims=True))
        coords = coords - center
        span = float(np.max(np.abs(coords)))
        if span > DEFAULT_TOL:
            coords = (coords / span) * 2.0

    return ShapeObject(
        name=name,
        dim=2,
        vertices=to_homogeneous(coords),
        edges=all_edges,
        vertex_labels=[f"s{i + 1}" for i in range(coords.shape[1])],
        description=f"Imported 2D SVG wireframe with {coords.shape[1]} vertices and {len(all_edges)} edges.",
    )


def parse_obj_mesh(
    obj_text: str,
    name: str = "Imported 3D OBJ",
    normalize: bool = True,
    max_vertices: int = 1500,
) -> ShapeObject:
    """Parse a Wavefront .obj 3D wireframe mesh into a 4xV ShapeObject."""
    if not obj_text or not obj_text.strip():
        raise ValueError("OBJ input is empty.")

    verts: list[tuple[float, float, float]] = []
    edge_set: set[tuple[int, int]] = set()

    for raw_line in obj_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]

        if tag == "v" and len(parts) >= 4:
            if len(verts) >= max_vertices:
                raise ValueError(
                    f"OBJ exceeds interactive limit of {max_vertices} vertices. "
                    "Please upload a simplified low-poly wireframe mesh."
                )
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag in ("f", "l") and len(parts) >= 3:
            indices: list[int] = []
            for tok in parts[1:]:
                v_str = tok.split("/")[0]
                if not v_str:
                    continue
                raw_idx = int(v_str)
                resolved = raw_idx - 1 if raw_idx > 0 else len(verts) + raw_idx
                if 0 <= resolved < len(verts):
                    indices.append(resolved)
            n_idx = len(indices)
            if n_idx >= 2:
                limit = n_idx if tag == "f" else n_idx - 1
                for i in range(limit):
                    u = indices[i]
                    v = indices[(i + 1) % n_idx]
                    if u != v:
                        edge_set.add((min(u, v), max(u, v)))

    if len(verts) < 2:
        raise ValueError("OBJ file must contain at least 2 valid 'v x y z' vertices.")

    edges = sorted(edge_set)
    if not edges:
        # Fallback: connect sequential vertices if no faces/lines were provided
        edges = [(i, i + 1) for i in range(len(verts) - 1)]

    coords = np.array(verts, dtype=np.float64).T
    if normalize:
        center = 0.5 * (np.min(coords, axis=1, keepdims=True) + np.max(coords, axis=1, keepdims=True))
        coords = coords - center
        span = float(np.max(np.abs(coords)))
        if span > DEFAULT_TOL:
            coords = (coords / span) * 1.6

    return ShapeObject(
        name=name,
        dim=3,
        vertices=to_homogeneous(coords),
        edges=edges,
        vertex_labels=[f"v{i + 1}" for i in range(coords.shape[1])],
        description=f"Imported 3D OBJ wireframe with {coords.shape[1]} vertices and {len(edges)} edges.",
    )
