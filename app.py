"""Interactive 2D/3D Linear Algebra Graphics & Transformation Engine.

Built strictly on Chapters 1 and 2 of:
    David C. Lay, Steven R. Lay, & Judi J. McDonald,
    *Linear Algebra and Its Applications (5th Edition)*.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.la_core import (
    analyze_matrix,
    clean_matrix,
    format_matrix_latex,
    format_vector_latex,
    matrix_inverse,
    partition_homogeneous_matrix,
    rref_with_steps,
    solve_linear_system,
)
from src.shapes import (
    ShapeObject,
    build_wireframe_segments_2d,
    build_wireframe_segments_3d,
    from_homogeneous,
    get_builtin_shapes,
    parse_custom_polygon,
)
from src.transforms import (
    TransformStep,
    apply_perspective_projection,
    apply_transform,
    commutator_check,
    compose_reversed,
    compose_transforms,
    custom_affine_2d,
    custom_affine_3d,
    projection_2d,
    projection_3d,
    reflection_2d,
    reflection_3d,
    rotation_2d,
    rotation_3d_x,
    rotation_3d_y,
    rotation_3d_z,
    scaling_2d,
    scaling_3d,
    shear_2d,
    shear_3d,
    translation_2d,
    translation_3d,
    verify_inverse_undo,
)

# ---------------------------------------------------------------------------
# Page Configuration & Minimal Theme-Safe CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LA Graphics & Transformation Engine",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, non-intrusive CSS: horizontal scroll safety for wide matrices + clean badges
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .katex-display {
        overflow-x: auto;
        overflow-y: hidden;
        padding: 0.25rem 0;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        line-height: 1.3;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .pill-ok {
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
    }
    .pill-err {
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
    }
    .pill-accent {
        background-color: #FFEDD5;
        color: #9A3412;
        border: 1px solid #FDBA74;
    }
    .pill-blue {
        background-color: #DBEAFE;
        color: #1E40AF;
        border: 1px solid #93C5FD;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------


def _init_state() -> None:
    defaults: dict[str, object] = {
        "dim_mode": "2D",
        "pipeline_2d": [
            TransformStep(
                "shear", "Shear (kx=0.35)", shear_2d(0.35, 0.0), 2,
                {"kx": 0.35, "ky": 0.0},
            ),
            TransformStep(
                "translate", "Translate (1.5, 0.5)", translation_2d(1.5, 0.5), 2,
                {"tx": 1.5, "ty": 0.5},
            ),
        ],
        "pipeline_3d": [
            TransformStep(
                "rotate_y", "Rotate Y 30°", rotation_3d_y(30.0), 3, {"angle": 30.0}
            ),
            TransformStep(
                "translate", "Translate (0, 0, -1.5)", translation_3d(0.0, 0.0, -1.5), 3,
                {"tx": 0.0, "ty": 0.0, "tz": -1.5},
            ),
        ],
        "selected_shape_2d": "Lay's Letter N (Sec 2.7)",
        "selected_shape_3d": "3D House (Lay Sec 2.7)",
        "apply_inverse": False,
        "show_basis": True,
        "show_grid": False,
        "show_subspaces": False,
        "show_perspective": False,
        "camera_d": 8.0,
        "overlay_swapped": False,
        "active_hint": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


# ---------------------------------------------------------------------------
# Quick Demo Preset Callbacks
# ---------------------------------------------------------------------------


def _load_preset_non_commutativity() -> None:
    st.session_state.dim_mode = "2D"
    st.session_state.selected_shape_2d = "Asymmetric House"
    st.session_state.pipeline_2d = [
        TransformStep("rotate", "Rotate 90°", rotation_2d(90.0), 2, {"angle": 90.0}),
        TransformStep("translate", "Translate (3, 0)", translation_2d(3.0, 0.0), 2, {"tx": 3.0, "ty": 0.0}),
    ]
    st.session_state.apply_inverse = False
    st.session_state.show_subspaces = False
    st.session_state.show_basis = False
    st.session_state.show_grid = False
    st.session_state.overlay_swapped = True
    st.session_state.active_hint = (
        "Non-Commutativity (Sec 2.1): Blue = Rotate 90° then Translate (3, 0); "
        "Amber = reversed order. Click 'Swap Order' to flip the active stack."
    )
    st.toast("Loaded Non-Commutativity demo (BA ≠ AB). Compare blue vs. amber!", icon="🔀")


def _load_preset_inverse_undo() -> None:
    st.session_state.dim_mode = "2D"
    st.session_state.selected_shape_2d = "Lay's Letter N (Sec 2.7)"
    st.session_state.pipeline_2d = [
        TransformStep("shear", "Shear (kx=0.35)", shear_2d(0.35, 0.0), 2, {"kx": 0.35, "ky": 0.0}),
        TransformStep("scale", "Scale (0.85, 1.0)", scaling_2d(0.85, 1.0), 2, {"sx": 0.85, "sy": 1.0}),
        TransformStep("translate", "Translate (1.5, 0.5)", translation_2d(1.5, 0.5), 2, {"tx": 1.5, "ty": 0.5}),
    ]
    st.session_state.apply_inverse = True
    st.session_state.show_subspaces = False
    st.session_state.show_basis = True
    st.session_state.show_grid = False
    st.session_state.overlay_swapped = False
    st.session_state.active_hint = (
        "Exact Inverse Undo (Sec 2.2): M⁻¹ computed via [M | I] ~ [I | M⁻¹] restores "
        "the amber mesh directly onto the original Letter N."
    )
    st.toast("Loaded Exact Inverse Undo demo. Open Tab 1 or Tab 3 to inspect M⁻¹!", icon="↩️")


def _load_preset_rank_collapse() -> None:
    st.session_state.dim_mode = "2D"
    st.session_state.selected_shape_2d = "Asymmetric House"
    st.session_state.pipeline_2d = [
        TransformStep(
            "project", "Project onto 35° Line", projection_2d("line_angle", 35.0), 2,
            {"mode": "line_angle", "angle": 35.0},
        ),
    ]
    st.session_state.apply_inverse = False
    st.session_state.show_subspaces = True
    st.session_state.show_basis = True
    st.session_state.show_grid = False
    st.session_state.overlay_swapped = False
    st.session_state.active_hint = (
        "Rank Collapse (Sec 2.8–2.9): Rank drops to 1/2 — the 2D house flattens onto "
        "Col(A) while Nul(A) collapses to the origin. Try toggling Inverse Undo!"
    )
    st.toast("Loaded Rank Collapse demo (Singular Matrix). Inspect Col(A) & Nul(A)!", icon="⚠️")


def _load_preset_3d_perspective() -> None:
    st.session_state.dim_mode = "3D"
    st.session_state.selected_shape_3d = "3D House (Lay Sec 2.7)"
    st.session_state.pipeline_3d = [
        TransformStep("rotate_y", "Rotate Y 30°", rotation_3d_y(30.0), 3, {"angle": 30.0}),
        TransformStep("rotate_x", "Rotate X 12°", rotation_3d_x(12.0), 3, {"angle": 12.0}),
        TransformStep("translate", "Translate (0, 0, -2.0)", translation_3d(0.0, 0.0, -2.0), 3, {"tx": 0.0, "ty": 0.0, "tz": -2.0}),
    ]
    st.session_state.apply_inverse = False
    st.session_state.show_subspaces = False
    st.session_state.show_basis = False
    st.session_state.show_perspective = True
    st.session_state.camera_d = 7.5
    st.session_state.overlay_swapped = False
    st.session_state.active_hint = (
        "3D Perspective Projection (Sec 2.7): Rays from viewer (0, 0, d) project the "
        "3D house onto the z = 0 plane. Adjust Camera Distance d in the sidebar."
    )
    st.toast("Loaded 3D Perspective demo. Drag Camera Distance d to see foreshortening!", icon="🎥")


def _reset_all() -> None:
    dim_now = 2 if st.session_state.dim_mode == "2D" else 3
    if dim_now == 2:
        st.session_state.pipeline_2d = []
    else:
        st.session_state.pipeline_3d = []
    st.session_state.apply_inverse = False
    st.session_state.show_perspective = False
    st.session_state.show_subspaces = False
    st.session_state.overlay_swapped = False
    st.session_state.active_hint = ""
    st.toast("Reset pipeline to Identity Matrix I.", icon="🧹")


# ---------------------------------------------------------------------------
# Light-Theme Plotly Rendering Helpers (Zero-Overlap Margins & Bottom Legends)
# ---------------------------------------------------------------------------


def _vec_length(v: np.ndarray) -> float:
    """Euclidean norm without calling np.linalg."""
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    return float(np.sqrt(np.sum(arr * arr)))


def _pretty_math_text(text: str, mat_symbol: str = "A") -> str:
    """Format ASCII math tokens into crisp Unicode math for UI labels & tables."""
    out = text
    if mat_symbol != "A":
        out = (
            out.replace("[A | I]", f"[{mat_symbol} | I]")
            .replace("[I | A^-1]", f"[I | {mat_symbol}⁻¹]")
            .replace("A^-1", f"{mat_symbol}⁻¹")
            .replace("A has ", f"{mat_symbol} has ")
            .replace("A is ", f"{mat_symbol} is ")
            .replace("A cannot ", f"{mat_symbol} cannot ")
            .replace("reduce A to", f"reduce {mat_symbol} to")
        )
    replacements = {
        "A^-1": "A⁻¹",
        "M^-1": "M⁻¹",
        "I_2": "I₂",
        "I_3": "I₃",
        "I_4": "I₄",
        "R^2": "ℝ²",
        "R^3": "ℝ³",
        "R^4": "ℝ⁴",
        "A^T": "Aᵀ",
        "|->": "↦",
    }
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def _add_2d_warped_grid(fig: go.Figure, M: np.ndarray, extent: int = 5) -> None:
    xs: list[float | None] = []
    ys: list[float | None] = []
    for c in range(-extent, extent + 1):
        pts_v = np.array([[c, c], [-extent, extent], [1.0, 1.0]], dtype=np.float64)
        tv = apply_transform(M, pts_v)
        xs.extend([float(tv[0, 0]), float(tv[0, 1]), None])
        ys.extend([float(tv[1, 0]), float(tv[1, 1]), None])

        pts_h = np.array([[-extent, extent], [c, c], [1.0, 1.0]], dtype=np.float64)
        th = apply_transform(M, pts_h)
        xs.extend([float(th[0, 0]), float(th[0, 1]), None])
        ys.extend([float(th[1, 0]), float(th[1, 1]), None])

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="Warped Grid",
            line=dict(color="rgba(37, 99, 235, 0.14)", width=1),
            hoverinfo="skip",
        )
    )


def _add_2d_basis_vectors(fig: go.Figure, A: np.ndarray) -> None:
    ae1 = A[:, 0]
    ae2 = A[:, 1]
    fig.add_trace(
        go.Scatter(
            x=[0.0, float(ae1[0])],
            y=[0.0, float(ae1[1])],
            mode="lines+markers",
            name="T(e₁) = A e₁",
            line=dict(color="#EF4444", width=3),
            marker=dict(size=8, symbol="arrow-bar-up", angleref="previous"),
            hovertemplate="T(e₁): (%{x:.2f}, %{y:.2f})<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, float(ae2[0])],
            y=[0.0, float(ae2[1])],
            mode="lines+markers",
            name="T(e₂) = A e₂",
            line=dict(color="#10B981", width=3),
            marker=dict(size=8, symbol="arrow-bar-up", angleref="previous"),
            hovertemplate="T(e₂): (%{x:.2f}, %{y:.2f})<extra></extra>",
        )
    )


def _add_2d_subspaces(fig: go.Figure, A: np.ndarray, scale: float = 5.5) -> None:
    diag = analyze_matrix(A)
    if diag.rank == 1 and diag.col_basis:
        v = diag.col_basis[0]
        ln = _vec_length(v)
        if ln > 1e-10:
            u = (v / ln) * scale
            fig.add_trace(
                go.Scatter(
                    x=[-float(u[0]), float(u[0])],
                    y=[-float(u[1]), float(u[1])],
                    mode="lines",
                    name="Col(A) Line",
                    line=dict(color="#D97706", width=2.5, dash="dashdot"),
                )
            )
    if diag.nullity == 1 and diag.nul_basis:
        v = diag.nul_basis[0]
        ln = _vec_length(v)
        if ln > 1e-10:
            u = (v / ln) * scale
            fig.add_trace(
                go.Scatter(
                    x=[-float(u[0]), float(u[0])],
                    y=[-float(u[1]), float(u[1])],
                    mode="lines",
                    name="Nul(A) → 0",
                    line=dict(color="#DC2626", width=2, dash="dot"),
                )
            )


def build_2d_figure(
    shape: ShapeObject,
    D_orig: np.ndarray,
    D_trans: np.ndarray,
    M: np.ndarray,
    *,
    show_grid: bool,
    show_basis: bool,
    show_subspaces: bool,
    D_overlay: np.ndarray | None = None,
    overlay_name: str = "Overlay",
    title: str = "2D Transformation Canvas",
) -> go.Figure:
    fig = go.Figure()
    A = M[:2, :2]

    if show_grid:
        _add_2d_warped_grid(fig, M)
    if show_subspaces:
        _add_2d_subspaces(fig, A)

    # Original mesh (muted slate gray, dashed)
    ox, oy = build_wireframe_segments_2d(D_orig, shape.edges)
    fig.add_trace(
        go.Scatter(
            x=ox,
            y=oy,
            mode="lines",
            name="Original (D)",
            line=dict(color="#94A3B8", width=2, dash="dash"),
            hoverinfo="skip",
        )
    )

    # Transformed mesh (primary blue, solid)
    tx, ty = build_wireframe_segments_2d(D_trans, shape.edges)
    fig.add_trace(
        go.Scatter(
            x=tx,
            y=ty,
            mode="lines",
            name="Transformed (MD)",
            line=dict(color="#2563EB", width=3),
            hoverinfo="skip",
        )
    )

    trans_cart = from_homogeneous(D_trans)
    fig.add_trace(
        go.Scatter(
            x=trans_cart[0, :],
            y=trans_cart[1, :],
            mode="markers",
            name="Vertices",
            text=shape.vertex_labels,
            marker=dict(color="#2563EB", size=7, line=dict(color="#FFFFFF", width=1.2)),
            hovertemplate="%{text}: (%{x:.2f}, %{y:.2f})<extra></extra>",
            showlegend=False,
        )
    )

    # Optional overlay (Undone M^-1 or Reversed Order AB vs BA — warm amber/orange)
    if D_overlay is not None:
        ex, ey = build_wireframe_segments_2d(D_overlay, shape.edges)
        fig.add_trace(
            go.Scatter(
                x=ex,
                y=ey,
                mode="lines",
                name=overlay_name,
                line=dict(color="#F97316", width=3, dash="dot"),
            )
        )

    if show_basis:
        _add_2d_basis_vectors(fig, A)

    fig.update_layout(
        title=dict(text=title, x=0.02, y=0.96, font=dict(size=15, color="#0F172A")),
        height=540,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", family="sans-serif"),
        margin=dict(l=45, r=40, t=55, b=120),
        xaxis=dict(
            title=dict(text="x₁", standoff=10),
            automargin=False,
            zeroline=True,
            zerolinecolor="#CBD5E1",
            zerolinewidth=1.5,
            gridcolor="#E2E8F0",
        ),
        yaxis=dict(
            title=dict(text="x₂", standoff=10),
            automargin=True,
            scaleanchor="x",
            scaleratio=1,
            zeroline=True,
            zerolinecolor="#CBD5E1",
            zerolinewidth=1.5,
            gridcolor="#E2E8F0",
        ),
        legend=dict(
            orientation="h",
            yref="container",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    return fig


def _add_3d_subspaces(fig: go.Figure, A: np.ndarray, scale: float = 3.2) -> None:
    diag = analyze_matrix(A)
    if diag.rank == 1 and len(diag.col_basis) == 1:
        v = diag.col_basis[0]
        ln = _vec_length(v)
        if ln > 1e-10:
            u = (v / ln) * scale
            fig.add_trace(
                go.Scatter3d(
                    x=[-u[0], u[0]], y=[-u[1], u[1]], z=[-u[2], u[2]],
                    mode="lines", name="Col(A) Line",
                    line=dict(color="#D97706", width=5),
                )
            )
    elif diag.rank == 2 and len(diag.col_basis) == 2:
        u1, u2 = diag.col_basis[0], diag.col_basis[1]
        l1, l2 = _vec_length(u1), _vec_length(u2)
        if l1 > 1e-10 and l2 > 1e-10:
            b1, b2 = (u1 / l1) * scale, (u2 / l2) * scale
            corners = np.array([-b1 - b2, b1 - b2, b1 + b2, -b1 + b2], dtype=np.float64)
            fig.add_trace(
                go.Mesh3d(
                    x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
                    i=[0, 0], j=[1, 2], k=[2, 3],
                    color="#F59E0B", opacity=0.22, name="Col(A) Plane", showlegend=True,
                )
            )

    if diag.nullity == 1 and len(diag.nul_basis) == 1:
        v = diag.nul_basis[0]
        ln = _vec_length(v)
        if ln > 1e-10:
            u = (v / ln) * scale
            fig.add_trace(
                go.Scatter3d(
                    x=[-u[0], u[0]], y=[-u[1], u[1]], z=[-u[2], u[2]],
                    mode="lines", name="Nul(A) → 0",
                    line=dict(color="#DC2626", width=5, dash="dash"),
                )
            )
    elif diag.nullity == 2 and len(diag.nul_basis) == 2:
        u1, u2 = diag.nul_basis[0], diag.nul_basis[1]
        l1, l2 = _vec_length(u1), _vec_length(u2)
        if l1 > 1e-10 and l2 > 1e-10:
            b1, b2 = (u1 / l1) * scale, (u2 / l2) * scale
            corners = np.array([-b1 - b2, b1 - b2, b1 + b2, -b1 + b2], dtype=np.float64)
            fig.add_trace(
                go.Mesh3d(
                    x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
                    i=[0, 0], j=[1, 2], k=[2, 3],
                    color="#EF4444", opacity=0.16, name="Nul(A) Plane", showlegend=True,
                )
            )


def build_3d_figure(
    shape: ShapeObject,
    D_orig: np.ndarray,
    D_trans: np.ndarray,
    M: np.ndarray,
    *,
    show_basis: bool,
    show_subspaces: bool,
    D_overlay: np.ndarray | None = None,
    overlay_name: str = "Overlay",
    persp_result: dict | None = None,
    title: str = "3D Transformation Canvas",
) -> go.Figure:
    fig = go.Figure()
    A = M[:3, :3]

    if show_subspaces:
        _add_3d_subspaces(fig, A)

    # Original mesh (only when perspective mode isn't already crowding the scene, or subtly dashed)
    if persp_result is None:
        ox, oy, oz = build_wireframe_segments_3d(D_orig, shape.edges)
        fig.add_trace(
            go.Scatter3d(
                x=ox, y=oy, z=oz, mode="lines",
                name="Original (D)",
                line=dict(color="#94A3B8", width=3, dash="dash"),
                hoverinfo="skip",
            )
        )

    # Transformed 3D mesh (primary blue)
    tx, ty, tz = build_wireframe_segments_3d(D_trans, shape.edges)
    fig.add_trace(
        go.Scatter3d(
            x=tx, y=ty, z=tz, mode="lines",
            name="Transformed (MD)",
            line=dict(color="#2563EB", width=5),
        )
    )

    trans_cart = from_homogeneous(D_trans)
    fig.add_trace(
        go.Scatter3d(
            x=trans_cart[0, :], y=trans_cart[1, :], z=trans_cart[2, :],
            mode="markers",
            text=shape.vertex_labels,
            marker=dict(color="#2563EB", size=4),
            hovertemplate="%{text}: (%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
            showlegend=False,
        )
    )

    # Optional overlay (Inverse Undo or Reversed Order)
    if D_overlay is not None:
        ex, ey, ez = build_wireframe_segments_3d(D_overlay, shape.edges)
        fig.add_trace(
            go.Scatter3d(
                x=ex, y=ey, z=ez, mode="lines",
                name=overlay_name,
                line=dict(color="#F97316", width=4.5, dash="dot"),
            )
        )

    # Optional 3D Perspective Projection rays, eye (0,0,d), z=0 plane & amber shadow
    if persp_result is not None:
        d_val = float(persp_result["d"])
        px, py, pz = build_wireframe_segments_3d(persp_result["projected_hom"], shape.edges)
        fig.add_trace(
            go.Scatter3d(
                x=px, y=py, z=pz, mode="lines",
                name="Perspective Image (z=0)",
                line=dict(color="#F97316", width=5),
            )
        )
        proj_cart = from_homogeneous(persp_result["projected_hom"])
        ray_x: list[float | None] = []
        ray_y: list[float | None] = []
        ray_z: list[float | None] = []
        for j in range(D_trans.shape[1]):
            if j in persp_result["invalid_vertex_indices"]:
                continue
            end_pt = trans_cart[:, j] if trans_cart[2, j] < 0 else proj_cart[:, j]
            ray_x.extend([0.0, float(end_pt[0]), None])
            ray_y.extend([0.0, float(end_pt[1]), None])
            ray_z.extend([d_val, float(end_pt[2]), None])
        fig.add_trace(
            go.Scatter3d(
                x=ray_x, y=ray_y, z=ray_z, mode="lines",
                name="Projection Rays",
                line=dict(color="rgba(249, 115, 22, 0.35)", width=2, dash="dot"),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[0.0], y=[0.0], z=[d_val],
                mode="markers",
                name=f"Viewer (0, 0, {d_val:g})",
                marker=dict(color="#EF4444", size=7, symbol="diamond"),
                hovertemplate=f"Viewer Eye: (0, 0, {d_val:g})<extra></extra>",
            )
        )
        valid_xy = proj_cart[:2, ~np.isnan(proj_cart[0, :])]
        span_xy = (
            min(max(3.2, float(np.max(np.abs(valid_xy))) * 1.2), 10.0)
            if valid_xy.size > 0
            else 3.5
        )
        fig.add_trace(
            go.Mesh3d(
                x=[-span_xy, span_xy, span_xy, -span_xy],
                y=[-span_xy, -span_xy, span_xy, span_xy],
                z=[0.0, 0.0, 0.0, 0.0],
                i=[0, 0], j=[1, 2], k=[2, 3],
                color="#94A3B8", opacity=0.16,
                name="xy-Plane (z=0)", showlegend=True,
            )
        )

    if show_basis:
        basis_meta = [("#EF4444", "T(e₁)"), ("#10B981", "T(e₂)"), ("#8B5CF6", "T(e₃)")]
        for i, (color, label) in enumerate(basis_meta):
            ae = A[:, i]
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0, float(ae[0])], y=[0.0, float(ae[1])], z=[0.0, float(ae[2])],
                    mode="lines+markers", name=label,
                    line=dict(color=color, width=4.5), marker=dict(size=3.5),
                )
            )

    fig.update_layout(
        title=dict(text=title, x=0.02, y=0.96, font=dict(size=15, color="#0F172A")),
        height=540,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A", family="sans-serif"),
        margin=dict(l=40, r=40, t=55, b=105),
        scene=dict(
            xaxis=dict(title="x", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            yaxis=dict(title="y", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            zaxis=dict(title="z", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            aspectmode="data",
        ),
        legend=dict(
            orientation="h",
            yref="container",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    return fig


def build_perspective_2d_screen(shape: ShapeObject, persp_result: dict) -> go.Figure:
    """Clean 2D camera screen projection on the z = 0 plane (Sec 2.7)."""
    n_verts = persp_result["projected_2d"].shape[1]
    proj_2d_hom = np.vstack([persp_result["projected_2d"], np.ones((1, n_verts))])
    sx, sy = build_wireframe_segments_2d(proj_2d_hom, shape.edges)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sx, y=sy, mode="lines",
            name="2D Screen Image (z = 0)",
            line=dict(color="#F97316", width=3),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=persp_result["projected_2d"][0, :],
            y=persp_result["projected_2d"][1, :],
            mode="markers",
            text=shape.vertex_labels,
            marker=dict(color="#F97316", size=6, line=dict(color="#FFFFFF", width=1)),
            hovertemplate="%{text}: (x*=%{x:.2f}, y*=%{y:.2f})<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(
            text=f"2D Perspective Screen View on xy-Plane (Viewer at z = {persp_result['d']:g})",
            x=0.02, y=0.95, font=dict(size=14, color="#0F172A"),
        ),
        height=370,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", family="sans-serif"),
        margin=dict(l=45, r=40, t=55, b=100),
        xaxis=dict(
            title=dict(text="x* = x / (1 - z/d)", standoff=10),
            automargin=False,
            zeroline=True,
            zerolinecolor="#CBD5E1",
            gridcolor="#E2E8F0",
        ),
        yaxis=dict(
            title=dict(text="y* = y / (1 - z/d)", standoff=10),
            automargin=True,
            scaleanchor="x",
            scaleratio=1,
            zeroline=True,
            zerolinecolor="#CBD5E1",
            gridcolor="#E2E8F0",
        ),
        legend=dict(
            orientation="h",
            yref="container",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar (Strictly 3 Numbered Input Sections)
# ---------------------------------------------------------------------------

with st.sidebar:
    # ---- Section 1: Workspace & Shape ----
    st.markdown("### 1. Workspace & Shape")
    dim_choice = st.segmented_control(
        "Dimension",
        options=["2D", "3D"],
        key="dim_mode",
        selection_mode="single",
        help="Switch between 2D (3×3 homogeneous matrices) and 3D (4×4 homogeneous matrices).",
    )
    if dim_choice is None:
        dim_choice = "2D"
    dim = 2 if dim_choice == "2D" else 3
    pipeline_key = "pipeline_2d" if dim == 2 else "pipeline_3d"
    shape_key = "selected_shape_2d" if dim == 2 else "selected_shape_3d"

    builtin_shapes = get_builtin_shapes(dim)
    shape_options = list(builtin_shapes.keys()) + (["Custom 2D Polygon"] if dim == 2 else [])
    if st.session_state[shape_key] not in shape_options:
        st.session_state[shape_key] = shape_options[0]

    chosen_shape_name = st.selectbox(
        "Geometric Object (Matrix D)",
        options=shape_options,
        key=shape_key,
        help="Object vertices are stored as columns of the homogeneous Data Matrix D (Lay Sec 2.7).",
    )

    active_shape: ShapeObject
    if dim == 2 and chosen_shape_name == "Custom 2D Polygon":
        with st.expander("Edit Custom Vertices", expanded=True):
            custom_txt = st.text_area(
                "Vertices (`x, y` separated by `;` or newline)",
                value="0, 0; 2.5, 0; 2.5, 1.2; 1.25, 2.2; 0, 1.2",
                height=85,
                help="Enter at least 2 coordinate pairs.",
            )
            closed_poly = st.checkbox("Close polygon loop", value=True)
            try:
                active_shape = parse_custom_polygon(custom_txt, closed=closed_poly)
            except ValueError as err:
                st.error(str(err))
                active_shape = builtin_shapes["Unit Square"]
    else:
        active_shape = builtin_shapes[chosen_shape_name]

    st.divider()

    # ---- Section 2: Add Transformation ----
    st.markdown("### 2. Add Transformation")
    if dim == 2:
        t_kind = st.selectbox(
            "Transformation Type",
            [
                "Rotation",
                "Translation",
                "Scaling",
                "Shear",
                "Reflection",
                "Projection (Singular)",
                "Custom 2D Matrix",
            ],
            help="Standard R² linear & affine matrices in 3×3 homogeneous form (Lay Sec 1.9 & 2.7).",
        )
        if t_kind == "Rotation":
            ang = st.slider("Angle θ (°)", -180.0, 180.0, 45.0, 5.0, help="Counterclockwise rotation about the origin.")
            pending_step = TransformStep("rotate", f"Rotate {ang:g}°", rotation_2d(ang), 2, {"angle": ang})
        elif t_kind == "Translation":
            c1, c2 = st.columns(2)
            tx = c1.number_input("tx", value=2.0, step=0.5, help="Horizontal shift (translation block b₁).")
            ty = c2.number_input("ty", value=1.0, step=0.5, help="Vertical shift (translation block b₂).")
            pending_step = TransformStep("translate", f"Translate ({tx:g}, {ty:g})", translation_2d(tx, ty), 2)
        elif t_kind == "Scaling":
            c1, c2 = st.columns(2)
            sx = c1.number_input("sx", value=1.5, step=0.25, help="Scale factor along x₁.")
            sy = c2.number_input("sy", value=0.75, step=0.25, help="Scale factor along x₂.")
            pending_step = TransformStep("scale", f"Scale ({sx:g}, {sy:g})", scaling_2d(sx, sy), 2)
        elif t_kind == "Shear":
            c1, c2 = st.columns(2)
            kx = c1.number_input("kx", value=0.5, step=0.25, help="Horizontal shear factor.")
            ky = c2.number_input("ky", value=0.0, step=0.25, help="Vertical shear factor.")
            pending_step = TransformStep("shear", f"Shear ({kx:g}, {ky:g})", shear_2d(kx, ky), 2)
        elif t_kind == "Reflection":
            rmode = st.selectbox(
                "Axis / Line",
                ["x_axis", "y_axis", "y_eq_x", "y_eq_neg_x", "origin", "line_angle"],
                help="Reflect across a coordinate axis, diagonal, or line at angle θ.",
            )
            rang = st.slider("Line angle θ (°)", -90.0, 90.0, 30.0, 5.0) if rmode == "line_angle" else 0.0
            lbl = f"Reflect ({rmode}{f' {rang:g}°' if rmode == 'line_angle' else ''})"
            pending_step = TransformStep("reflect", lbl, reflection_2d(rmode, rang), 2)
        elif t_kind == "Projection (Singular)":
            pmode = st.selectbox(
                "Target Subspace",
                ["x_axis", "y_axis", "line_angle", "origin"],
                help="Singular map that collapses 2D space onto a 1D line or origin (rank < 2).",
            )
            pang = st.slider("Line angle θ (°)", -90.0, 90.0, 35.0, 5.0) if pmode == "line_angle" else 0.0
            lbl = f"Project ({pmode}{f' {pang:g}°' if pmode == 'line_angle' else ''})"
            pending_step = TransformStep("project", lbl, projection_2d(pmode, pang), 2)
        else:
            with st.expander("Edit Custom 2×2 Block A & b", expanded=True):
                r1 = st.columns(3)
                a11 = r1[0].number_input("a₁₁", value=1.0, step=0.5, key="s_c2_11")
                a12 = r1[1].number_input("a₁₂", value=2.0, step=0.5, key="s_c2_12")
                tx = r1[2].number_input("b₁", value=0.0, step=0.5, key="s_c2_tx")
                r2 = st.columns(3)
                a21 = r2[0].number_input("a₂₁", value=0.5, step=0.5, key="s_c2_21")
                a22 = r2[1].number_input("a₂₂", value=1.0, step=0.5, key="s_c2_22")
                ty = r2[2].number_input("b₂", value=0.0, step=0.5, key="s_c2_ty")
            pending_step = TransformStep("custom", "Custom 2D Affine", custom_affine_2d(a11, a12, a21, a22, tx, ty), 2)
    else:
        t_kind = st.selectbox(
            "Transformation Type",
            [
                "Rotate X",
                "Rotate Y",
                "Rotate Z",
                "Translation",
                "Scaling",
                "Shear",
                "Reflection",
                "Projection (Singular)",
                "Custom 3D Matrix",
            ],
            help="Standard R³ linear & affine matrices in 4×4 homogeneous form (Lay Sec 2.7).",
        )
        if t_kind == "Rotate X":
            ang = st.slider("Angle θx (°)", -180.0, 180.0, 30.0, 5.0)
            pending_step = TransformStep("rotate_x", f"Rotate X {ang:g}°", rotation_3d_x(ang), 3)
        elif t_kind == "Rotate Y":
            ang = st.slider("Angle θy (°)", -180.0, 180.0, 35.0, 5.0)
            pending_step = TransformStep("rotate_y", f"Rotate Y {ang:g}°", rotation_3d_y(ang), 3)
        elif t_kind == "Rotate Z":
            ang = st.slider("Angle θz (°)", -180.0, 180.0, 45.0, 5.0)
            pending_step = TransformStep("rotate_z", f"Rotate Z {ang:g}°", rotation_3d_z(ang), 3)
        elif t_kind == "Translation":
            c1, c2, c3 = st.columns(3)
            tx = c1.number_input("tx", value=1.0, step=0.5, key="s_t3_x")
            ty = c2.number_input("ty", value=0.5, step=0.5, key="s_t3_y")
            tz = c3.number_input("tz", value=-1.0, step=0.5, key="s_t3_z")
            pending_step = TransformStep("translate", f"Translate ({tx:g},{ty:g},{tz:g})", translation_3d(tx, ty, tz), 3)
        elif t_kind == "Scaling":
            c1, c2, c3 = st.columns(3)
            sx = c1.number_input("sx", value=1.5, step=0.25, key="s_s3_x")
            sy = c2.number_input("sy", value=1.0, step=0.25, key="s_s3_y")
            sz = c3.number_input("sz", value=0.5, step=0.25, key="s_s3_z")
            pending_step = TransformStep("scale", f"Scale ({sx:g},{sy:g},{sz:g})", scaling_3d(sx, sy, sz), 3)
        elif t_kind == "Shear":
            c1, c2 = st.columns(2)
            sxy = c1.number_input("xy", value=0.5, step=0.25)
            sxz = c2.number_input("xz", value=0.0, step=0.25)
            pending_step = TransformStep("shear", f"Shear (xy={sxy:g}, xz={sxz:g})", shear_3d(xy=sxy, xz=sxz), 3)
        elif t_kind == "Reflection":
            plane = st.selectbox("Plane", ["xy", "xz", "yz", "origin"])
            pending_step = TransformStep("reflect", f"Reflect ({plane})", reflection_3d(plane), 3)
        elif t_kind == "Projection (Singular)":
            target = st.selectbox(
                "Target Subspace",
                ["xy_plane", "xz_plane", "yz_plane", "x_axis", "y_axis", "z_axis", "origin"],
                help="Flattens 3D objects onto a 2D plane (rank 2), 1D line (rank 1), or origin.",
            )
            pending_step = TransformStep("project", f"Project ({target})", projection_3d(target), 3)
        else:
            with st.expander("Edit Custom 3×3 Block A", expanded=True):
                A_in = np.eye(3, dtype=np.float64)
                for r in range(3):
                    cols = st.columns(3)
                    for c in range(3):
                        A_in[r, c] = cols[c].number_input(
                            f"a{r+1}{c+1}", value=float(1.0 if r == c else 0.0), step=0.5, key=f"s_c3_{r}_{c}"
                        )
            pending_step = TransformStep("custom", "Custom 3D Affine", custom_affine_3d(A_in), 3)

    if st.button("Add to Pipeline", type="primary", width="stretch"):
        st.session_state[pipeline_key].append(pending_step)
        st.session_state.active_hint = ""
        st.rerun()

    st.divider()

    # ---- Section 3: Display & Inverse Controls ----
    st.markdown("### 3. Display & Inverse Controls")
    st.toggle(
        "Apply Inverse Undo (M⁻¹)",
        key="apply_inverse",
        help="Computes M⁻¹ via [M | I] ~ [I | M⁻¹] (Sec 2.2) and overlays M⁻¹(MD) to verify exact recovery.",
    )
    if dim == 2:
        st.toggle(
            "Show Basis Vectors",
            key="show_basis",
            help="Displays T(e₁) and T(e₂), which equal the columns of linear block A (Sec 1.9 Thm 10).",
        )
        st.toggle(
            "Show Warped Grid",
            key="show_grid",
            help="Shows how the transformation maps standard grid lines while preserving parallelism.",
        )
        st.toggle(
            "Show Col(A) / Nul(A)",
            key="show_subspaces",
            help="Draws 1D Column Space and Null Space lines whenever rank(A) < 2 (Sec 2.8–2.9).",
        )
    else:
        st.toggle(
            "Show Perspective Projection",
            key="show_perspective",
            help="Projects the 3D object onto z = 0 from viewer (0, 0, d) using Lay Sec 2.7 matrix P.",
        )
        if st.session_state.show_perspective:
            st.slider(
                "Camera Distance d",
                min_value=3.5,
                max_value=25.0,
                step=0.5,
                key="camera_d",
                help="Viewer position (0, 0, d) on the +z axis. Smaller d increases foreshortening.",
            )
        st.toggle(
            "Show Basis Vectors",
            key="show_basis",
            help="Displays transformed standard basis vectors T(e₁), T(e₂), T(e₃).",
        )
        st.toggle(
            "Show Col(A) / Nul(A)",
            key="show_subspaces",
            help="Overlays 1D/2D Column Space and Null Space subspaces when rank(A) < 3.",
        )


# ---------------------------------------------------------------------------
# Compute Core Pipeline State (Strictly via src/la_core.py & src/transforms.py)
# ---------------------------------------------------------------------------

active_pipeline: list[TransformStep] = st.session_state[pipeline_key]
M_composite = compose_transforms(active_pipeline, dim)
block_info = partition_homogeneous_matrix(M_composite)
A_linear = block_info["A"]
b_trans = block_info["b"]

D_original = active_shape.vertices
D_transformed = apply_transform(M_composite, D_original)

linear_diag = analyze_matrix(A_linear)
hom_diag = analyze_matrix(M_composite)
inv_result = matrix_inverse(M_composite)

# Optional Inverse Undo
undo_info = (
    verify_inverse_undo(M_composite, D_original, active_pipeline)
    if st.session_state.apply_inverse
    else None
)

# Optional Reversed-Order Overlay (for Non-Commutativity visual comparison)
M_reversed = compose_reversed(active_pipeline, dim) if len(active_pipeline) >= 2 else None
D_reversed = apply_transform(M_reversed, D_original) if M_reversed is not None else None

# Optional 3D Perspective Projection
persp_result = (
    apply_perspective_projection(D_transformed, float(st.session_state.camera_d))
    if (dim == 3 and st.session_state.show_perspective)
    else None
)


# ---------------------------------------------------------------------------
# A. Minimalistic Top Header & Quick Demo Presets Bar
# ---------------------------------------------------------------------------

st.title("2D / 3D Linear Algebra Graphics Engine")
st.caption(
    "Interactive matrix transformation & subspace explorer strictly built on Lay, Lay, & McDonald (5th Ed.), Chapters 1–2."
)

with st.container(border=True):
    p_cols = st.columns(5, gap="small")
    with p_cols[0]:
        st.button(
            "🔀 Non-Commutativity",
            on_click=_load_preset_non_commutativity,
            width="stretch",
            help="Compare Rotate 90° → Translate vs. Translate → Rotate 90° (Sec 2.1).",
        )
    with p_cols[1]:
        st.button(
            "↩️ Exact Inverse Undo",
            on_click=_load_preset_inverse_undo,
            width="stretch",
            help="Transform Lay's Letter N and recover it via [M | I] ~ [I | M⁻¹] (Sec 2.2).",
        )
    with p_cols[2]:
        st.button(
            "⚠️ Rank Collapse",
            on_click=_load_preset_rank_collapse,
            width="stretch",
            help="Project onto a 35° line to trigger a singular rank-1 collapse (Sec 2.8–2.9).",
        )
    with p_cols[3]:
        st.button(
            "🎥 3D Perspective",
            on_click=_load_preset_3d_perspective,
            width="stretch",
            help="Project the 3D House onto z = 0 from viewer (0, 0, d) (Sec 2.7).",
        )
    with p_cols[4]:
        st.button(
            "🧹 Reset All",
            on_click=_reset_all,
            width="stretch",
            help="Clear active transformations and return to Identity Matrix I.",
        )

if st.session_state.active_hint:
    st.caption(f"💡 {st.session_state.active_hint}")


# ---------------------------------------------------------------------------
# C1. Primary Visual Stage (Top Zone: 65% Canvas | 35% Active Pipeline)
# ---------------------------------------------------------------------------

stage_left, stage_right = st.columns([65, 35], gap="medium")

with stage_left:
    with st.container(border=True):
        # Concise Status Badge Strip directly above the canvas
        if hom_diag.is_invertible:
            status_html = (
                f'<span class="status-pill pill-ok">✓ Invertible • Full Rank ({linear_diag.rank}/{dim})</span>'
            )
        else:
            status_html = (
                f'<span class="status-pill pill-err">⚠ Singular • Rank Collapsed ({linear_diag.rank}/{dim})</span>'
            )
        status_html += f'<span class="status-pill pill-blue">{dim}D • {active_shape.name}</span>'

        if st.session_state.apply_inverse and undo_info and undo_info["is_invertible"]:
            status_html += '<span class="status-pill pill-accent">↩ Inverse M⁻¹ Active</span>'
        elif dim == 3 and persp_result is not None:
            status_html += f'<span class="status-pill pill-accent">🎥 Perspective d = {st.session_state.camera_d:g}</span>'
        elif st.session_state.overlay_swapped and D_reversed is not None:
            status_html += '<span class="status-pill pill-accent">🔀 Reversed Order Overlay</span>'

        st.markdown(status_html, unsafe_allow_html=True)

        # Determine single clean amber overlay (avoid stacking conflicting overlays)
        D_overlay = None
        overlay_label = ""
        if undo_info and undo_info["is_invertible"]:
            D_overlay = undo_info["D_restored"]
            overlay_label = "Restored M⁻¹(MD)"
        elif st.session_state.overlay_swapped and D_reversed is not None and persp_result is None:
            D_overlay = D_reversed
            overlay_label = "Reversed Order (M_rev D)"

        if dim == 2:
            fig_canvas = build_2d_figure(
                active_shape,
                D_original,
                D_transformed,
                M_composite,
                show_grid=bool(st.session_state.show_grid),
                show_basis=bool(st.session_state.show_basis),
                show_subspaces=bool(st.session_state.show_subspaces),
                D_overlay=D_overlay,
                overlay_name=overlay_label,
                title=f"2D Canvas — {active_shape.name}",
            )
            st.plotly_chart(fig_canvas, width="stretch", theme=None)
        else:
            fig_canvas = build_3d_figure(
                active_shape,
                D_original,
                D_transformed,
                M_composite,
                show_basis=bool(st.session_state.show_basis),
                show_subspaces=bool(st.session_state.show_subspaces),
                D_overlay=D_overlay,
                overlay_name=overlay_label,
                persp_result=persp_result,
                title=f"3D Canvas — {active_shape.name}",
            )
            st.plotly_chart(fig_canvas, width="stretch", theme=None)

            if persp_result is not None:
                if not persp_result["all_valid"]:
                    st.error(
                        f"Clipping warning: {len(persp_result['invalid_vertex_indices'])} vertex/vertices "
                        f"have z ≥ d = {st.session_state.camera_d:g}. Increase Camera Distance d."
                    )
                st.plotly_chart(
                    build_perspective_2d_screen(active_shape, persp_result),
                    width="stretch",
                    theme=None,
                )

        # Clean contextual feedback for Inverse Undo
        if undo_info is not None:
            if undo_info["is_invertible"]:
                shoes_txt = (
                    " • Shoes-and-Socks $(A_k\\cdots A_1)^{-1} = A_1^{-1}\\cdots A_k^{-1}$ verified"
                    if (undo_info["shoes_and_socks_verified"] and len(active_pipeline) >= 2)
                    else ""
                )
                st.success(
                    f"Exact recovery verified: $\\|M^{{-1}}(MD) - D\\|_\\infty = "
                    f"{undo_info['max_reconstruction_error']:.2e}${shoes_txt}."
                )
            else:
                st.error(
                    f"Cannot invert singular matrix: "
                    f"{_pretty_math_text(undo_info['inverse_result'].reason, 'M')}"
                )

with stage_right:
    with st.container(border=True):
        st.markdown("#### Active Pipeline")

        if not active_pipeline:
            st.info(
                "Identity Matrix **I** active. Add a transformation from the left sidebar "
                "or pick a Quick Demo above."
            )
        else:
            for idx, step in enumerate(active_pipeline):
                with st.container(border=True):
                    r_lbl, r_up, r_dn, r_rm = st.columns(
                        [4.6, 1.2, 1.2, 1.2], gap="small", vertical_alignment="center"
                    )
                    r_lbl.markdown(f"**A{idx + 1}** · {step.label}")
                    if r_up.button(
                        "↑",
                        key=f"p_up_{dim}_{idx}",
                        type="tertiary",
                        disabled=(idx == 0),
                        help="Move up (apply earlier)",
                    ):
                        active_pipeline[idx - 1], active_pipeline[idx] = (
                            active_pipeline[idx],
                            active_pipeline[idx - 1],
                        )
                        st.rerun()
                    if r_dn.button(
                        "↓",
                        key=f"p_dn_{dim}_{idx}",
                        type="tertiary",
                        disabled=(idx == len(active_pipeline) - 1),
                        help="Move down (apply later)",
                    ):
                        active_pipeline[idx + 1], active_pipeline[idx] = (
                            active_pipeline[idx],
                            active_pipeline[idx + 1],
                        )
                        st.rerun()
                    if r_rm.button(
                        "✕",
                        key=f"p_rm_{dim}_{idx}",
                        type="tertiary",
                        help="Remove step",
                    ):
                        active_pipeline.pop(idx)
                        st.rerun()

            if len(active_pipeline) >= 2:
                act1, act2 = st.columns(2, gap="small")
                if act1.button(
                    "⇄ Swap Order",
                    width="stretch",
                    help="Reverse pipeline order to demonstrate AB ≠ BA (Sec 2.1).",
                ):
                    st.session_state[pipeline_key] = list(reversed(active_pipeline))
                    diff_val = float(np.max(np.abs(M_composite - M_reversed))) if M_reversed is not None else 0.0
                    st.toast(
                        f"Swapped pipeline order! Max |M_fwd − M_rev| = {diff_val:.3f}",
                        icon="🔀",
                    )
                    st.rerun()
                if act2.button("Clear Stack", width="stretch", help="Reset stack to Identity Matrix I."):
                    st.session_state[pipeline_key] = []
                    st.session_state.overlay_swapped = False
                    st.rerun()

                st.checkbox(
                    "Overlay reversed order (AB vs BA)",
                    key="overlay_swapped",
                    help="Draw the reversed-order composition in amber to visually test commutativity.",
                )
            else:
                if st.button("Clear Stack", width="stretch"):
                    st.session_state[pipeline_key] = []
                    st.rerun()

        st.divider()

        # Compact 1-line composition equation
        if active_pipeline:
            order_tex = " ".join(f"A_{{{i}}}" for i in range(len(active_pipeline), 0, -1))
            st.latex(rf"M = {order_tex}")
        else:
            st.latex(rf"M = I_{{{dim + 1}}}")

        # 3 concise inline metrics (short labels — zero truncation)
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Rank", f"{linear_diag.rank}/{dim}", help="dim(Col A) = number of pivot columns.")
        mc2.metric("Nullity", str(linear_diag.nullity), help="dim(Nul A) = number of free variables.")
        mc3.metric("Invertible", "Yes" if hom_diag.is_invertible else "No", help="Invertible Matrix Theorem (Sec 2.3).")


# ---------------------------------------------------------------------------
# C2. Tabbed Mathematical Inspector (Bottom Zone — Full Width, 4 Clean Tabs)
# ---------------------------------------------------------------------------

st.markdown("")
tab_mat, tab_thm, tab_rref, tab_data = st.tabs(
    [
        "Matrices & Inverse",
        "Theorems & Subspaces (Ch. 1–2)",
        "Step-by-Step RREF Trace",
        "Vertex Data Matrices (D → D')",
    ]
)


# ---- Tab 1: Matrices & Inverse ----
with tab_mat:
    m_col1, m_col2 = st.columns(2, gap="medium")

    with m_col1:
        with st.container(border=True):
            st.markdown("#### Composite Homogeneous Matrix $M$ (Sec 2.1 & 2.7)")
            st.caption("Multiplying right-to-left applies $A_1$ first, then $A_2$, ..., then $A_k$.")
            order_tex = (
                " ".join(f"A_{{{i}}}" for i in range(len(active_pipeline), 0, -1))
                if active_pipeline
                else f"I_{{{dim + 1}}}"
            )
            st.latex(rf"M = {order_tex} = {format_matrix_latex(M_composite, aug_col=dim)}")

    with m_col2:
        with st.container(border=True):
            st.markdown("#### Partitioned Block Form (Sec 2.4)")
            st.caption("Affine block structure $M = \\begin{bmatrix} A & \\mathbf{b} \\\\ \\mathbf{0}^T & 1 \\end{bmatrix}$.")
            st.latex(
                rf"A = {format_matrix_latex(A_linear)}, \qquad \mathbf{{b}} = {format_vector_latex(b_trans)}"
            )

    with st.container(border=True):
        st.markdown("#### Matrix Inverse $M^{-1}$ via $[M \\mid I] \\sim [I \\mid M^{-1}]$ (Sec 2.2)")
        if inv_result.is_invertible and inv_result.inverse is not None:
            st.success(_pretty_math_text(inv_result.reason, "M"))
            st.latex(rf"M^{{-1}} = {format_matrix_latex(inv_result.inverse, aug_col=dim)}")
        else:
            st.error(_pretty_math_text(inv_result.reason, "M"))

    if len(active_pipeline) >= 2 and M_reversed is not None:
        with st.expander("Non-Commutativity Comparison: Forward vs. Reversed Order (Sec 2.1)", expanded=False):
            comm = commutator_check(
                active_pipeline[0].matrix,
                compose_transforms(active_pipeline[1:], dim),
            )
            diff_mat = clean_matrix(M_composite - M_reversed)
            max_d = float(np.max(np.abs(diff_mat)))
            if max_d <= 1e-8:
                st.success(f"Forward and reversed pipelines commute (max difference = {max_d:.2e}).")
            else:
                st.warning(f"Non-commutative composition: max $|M_{{\\text{{fwd}}}} - M_{{\\text{{rev}}}}| = {max_d:.4f}$.")
            nc1, nc2 = st.columns(2, gap="medium")
            with nc1:
                st.markdown("**Forward ($M_{\\text{fwd}}$)**")
                st.latex(rf"M_{{\text{{fwd}}}} = {format_matrix_latex(M_composite)}")
            with nc2:
                st.markdown("**Reversed ($M_{\\text{rev}}$)**")
                st.latex(rf"M_{{\text{{rev}}}} = {format_matrix_latex(M_reversed)}")
            st.markdown("**Difference ($M_{\\text{fwd}} - M_{\\text{rev}}$)**")
            st.latex(rf"M_{{\text{{fwd}}}} - M_{{\text{{rev}}}} = {format_matrix_latex(diff_mat)}")

    if persp_result is not None:
        with st.container(border=True):
            st.markdown("#### 3D Perspective Projection Matrix $P$ (Lay Sec 2.7)")
            st.caption(
                f"Projects 3D homogeneous coordinates onto $z = 0$ from viewer $(0, 0, {persp_result['d']:g})$ "
                f"followed by division by $w = 1 - z/d$."
            )
            st.latex(
                rf"P = \begin{{bmatrix}} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & -1/d & 1 \end{{bmatrix}} = {format_matrix_latex(persp_result['P'], precision=4)}"
            )


# ---- Tab 2: Theorems & Subspaces (Ch. 1–2) ----
with tab_thm:
    # Compact 4-metric summary (short 1-2 word labels)
    tm1, tm2, tm3, tm4 = st.columns(4)
    tm1.metric("Rank", str(linear_diag.rank), help="dim(Col A)")
    tm2.metric("Nullity", str(linear_diag.nullity), help="dim(Nul A)")
    tm3.metric("Rank Thm", f"{linear_diag.rank} + {linear_diag.nullity} = {dim}", help="Sec 2.9: rank(A) + dim(Nul A) = n.")
    tm4.metric("1-to-1 / Onto", "Both ✓" if (linear_diag.is_one_to_one and linear_diag.is_onto) else "Neither ✕")

    if linear_diag.rank < dim:
        st.warning(f"**Geometric Interpretation:** {_pretty_math_text(linear_diag.geometric_collapse_description)}")
    else:
        st.info(f"**Geometric Interpretation:** {_pretty_math_text(linear_diag.geometric_collapse_description)}")

    sub1, sub2 = st.columns(2, gap="medium")
    with sub1:
        with st.container(border=True):
            st.markdown("#### Basis for $\\text{Col}(A)$ (Sec 2.8 Thm 13)")
            piv_1based = [c + 1 for c in linear_diag.rref_result.pivot_cols]
            st.caption(f"Pivot columns of original $A$: `{piv_1based if piv_1based else 'None'}`.")
            if linear_diag.col_basis:
                col_tex = ",\\; ".join(format_vector_latex(v) for v in linear_diag.col_basis)
                st.latex(rf"\mathcal{{B}}_{{\text{{Col}}}} = \left\{{ {col_tex} \right\}}")
            else:
                st.latex(r"\text{Col}(A) = \{\mathbf{0}\}")

    with sub2:
        with st.container(border=True):
            st.markdown("#### Basis for $\\text{Nul}(A)$ (Sec 1.5 & 2.8)")
            free_1based = [c + 1 for c in linear_diag.rref_result.free_cols]
            st.caption(f"Free variable columns of $A\\mathbf{{x}} = \\mathbf{{0}}$: `{free_1based if free_1based else 'None'}`.")
            if linear_diag.nul_basis:
                nul_tex = ",\\; ".join(format_vector_latex(v) for v in linear_diag.nul_basis)
                st.latex(rf"\mathcal{{B}}_{{\text{{Nul}}}} = \left\{{ {nul_tex} \right\}}")
                if linear_diag.dependence_relation:
                    st.caption(f"**Dependence Relation (Sec 1.7):** `{linear_diag.dependence_relation}`")
            else:
                st.latex(r"\text{Nul}(A) = \{\mathbf{0}\} \quad (\text{columns linearly independent})")

    with st.container(border=True):
        st.markdown("#### Invertible Matrix Theorem Checklist (Lay Sec 2.3 & 2.9)")
        imt_df = pd.DataFrame(
            [
                {
                    "Clause": item["id"],
                    "Section": item["section"],
                    "Equivalent Statement": _pretty_math_text(item["statement"]),
                    "Holds": "✓ True" if item["status"] else "✕ False",
                }
                for item in linear_diag.imt_checklist
            ]
        )
        st.dataframe(imt_df, width="stretch", hide_index=True)

    with st.expander("Test Span & Solve Ax = b (Sec 1.3–1.5)", expanded=False):
        st.caption(f"Enter a target vector $\\mathbf{{b}} \\in \\mathbb{{R}}^{dim}$ to test whether $\\mathbf{{b}} \\in \\text{{Col}}(A)$.")
        b_cols = st.columns(dim)
        b_query = np.array(
            [
                b_cols[i].number_input(f"b{i + 1}", value=1.0 if i == 0 else 0.0, step=0.5, key=f"q_b_{dim}_{i}")
                for i in range(dim)
            ],
            dtype=np.float64,
        )
        sol = solve_linear_system(A_linear, b_query)
        if sol.is_consistent:
            st.success(f"Consistent ({sol.solution_type} solution): $\\mathbf{{b}} \\in \\text{{Col}}(A)$.")
        else:
            st.error("Inconsistent: $\\mathbf{{b}} \\notin \\text{{Col}}(A)$ (no solution).")
        st.latex(sol.parametric_latex)


# ---- Tab 3: Step-by-Step RREF Trace ----
with tab_rref:
    tr_ctrl1, tr_ctrl2 = st.columns([2, 1], vertical_alignment="center")
    with tr_ctrl1:
        trace_target = st.segmented_control(
            "Trace Matrix",
            options=["RREF of A", "Inverse [A | I]", "Inverse [M | I]"],
            default="Inverse [M | I]",
            selection_mode="single",
            help="Inspect every Interchange, Scaling, and Replacement step executed from scratch.",
        )
        if trace_target is None:
            trace_target = "Inverse [M | I]"
    with tr_ctrl2:
        show_all_steps = st.toggle("Show All Steps", value=True, help="Expand all numbered step cards vertically.")

    if trace_target == "RREF of A":
        rref_tr = rref_with_steps(A_linear)
        trace_steps = rref_tr.steps
        aug_split = None
        st.caption(
            f"Completed in {len(trace_steps) - 1} elementary row operation(s). "
            f"Pivot columns (1-based): {[c + 1 for c in rref_tr.pivot_cols]}."
        )
    elif trace_target == "Inverse [A | I]":
        inv_tr = matrix_inverse(A_linear)
        trace_steps = inv_tr.steps
        aug_split = A_linear.shape[1]
        st.caption(_pretty_math_text(inv_tr.reason, "A"))
    else:
        trace_steps = inv_result.steps
        aug_split = M_composite.shape[1]
        st.caption(_pretty_math_text(inv_result.reason, "M"))

    if show_all_steps:
        for stp in trace_steps:
            with st.container(border=True):
                st.markdown(
                    f"**Step {stp.step_num}** · `{stp.phase}` · **{stp.operation_type}**: `{stp.notation}`"
                )
                st.caption(stp.description)
                st.latex(format_matrix_latex(stp.matrix, aug_col=aug_split))
    else:
        max_idx = max(0, len(trace_steps) - 1)
        sel_idx = st.slider("Step", 0, max_idx, max_idx) if max_idx > 0 else 0
        stp = trace_steps[sel_idx]
        with st.container(border=True):
            st.markdown(
                f"**Step {stp.step_num} / {max_idx}** · `{stp.phase}` · **{stp.operation_type}**: `{stp.notation}`"
            )
            st.caption(stp.description)
            st.latex(format_matrix_latex(stp.matrix, aug_col=aug_split))


# ---- Tab 4: Vertex Data Matrices (D -> D') ----
with tab_data:
    orig_cart = from_homogeneous(D_original)
    trans_cart = from_homogeneous(D_transformed)

    def _build_vertex_df(cart: np.ndarray, hom: np.ndarray) -> pd.DataFrame:
        rows = []
        for j in range(cart.shape[1]):
            row: dict[str, object] = {
                "Vertex": active_shape.vertex_labels[j],
                "x": round(float(cart[0, j]), 3),
                "y": round(float(cart[1, j]), 3),
            }
            if dim == 3:
                row["z"] = round(float(cart[2, j]), 3)
            row["w"] = round(float(hom[-1, j]), 3)
            rows.append(row)
        return pd.DataFrame(rows)

    d_left, d_right = st.columns(2, gap="medium")
    with d_left:
        with st.container(border=True):
            st.markdown("#### Original Vertices ($D$)")
            st.caption(f"Matrix shape: `{D_original.shape[0]} × {D_original.shape[1]}`")
            st.dataframe(_build_vertex_df(orig_cart, D_original), width="stretch", hide_index=True)

    with d_right:
        with st.container(border=True):
            st.markdown("#### Transformed Vertices ($D' = MD$)")
            st.caption(f"Matrix shape: `{D_transformed.shape[0]} × {D_transformed.shape[1]}`")
            st.dataframe(_build_vertex_df(trans_cart, D_transformed), width="stretch", hide_index=True)

    if persp_result is not None:
        with st.container(border=True):
            st.markdown(f"#### 3D Perspective Dehomogenization ($w = 1 - z/d$, $d = {persp_result['d']:g}$)")
            p_rows = []
            for j in range(D_transformed.shape[1]):
                xv = persp_result["projected_2d"][0, j]
                yv = persp_result["projected_2d"][1, j]
                p_rows.append(
                    {
                        "Vertex": active_shape.vertex_labels[j],
                        "x": round(float(trans_cart[0, j]), 3),
                        "y": round(float(trans_cart[1, j]), 3),
                        "z": round(float(trans_cart[2, j]), 3),
                        "w = 1 - z/d": round(float(persp_result["w_factors"][j]), 4),
                        "x* = x/w": None if np.isnan(xv) else round(float(xv), 3),
                        "y* = y/w": None if np.isnan(yv) else round(float(yv), 3),
                    }
                )
            st.dataframe(pd.DataFrame(p_rows), width="stretch", hide_index=True)
