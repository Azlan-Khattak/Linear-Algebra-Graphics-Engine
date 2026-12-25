"""FastAPI REST endpoints for the 2D/3D Linear Algebra Graphics Engine."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from .la_core import (
    RowOpStep,
    analyze_matrix,
    clean_matrix,
    compare_pivoting_precision,
    format_matrix_latex,
    format_vector_latex,
    matrix_inverse,
    partition_homogeneous_matrix,
    solve_linear_system,
)
from .schemas import (
    ChallengeInfo,
    ChallengeValidateRequest,
    ChallengeValidateResponse,
    DiagnosticsResponse,
    EvaluateRequest,
    EvaluateResponse,
    IMTClause,
    InverseInfoResponse,
    ParseObjRequest,
    ParsePolygonRequest,
    ParseSvgRequest,
    PartitionedBlocksResponse,
    PerspectiveInfoResponse,
    PivotingRunSummary,
    PrecisionLabRequest,
    PrecisionLabResponse,
    PresetInfo,
    RowOpStepResponse,
    ShapePayload,
    SolveRequest,
    SolveResponse,
    StepMatrixInfo,
    TraceResponse,
    UndoInfoResponse,
)
from .shapes import (
    ShapeObject,
    get_builtin_shapes,
    parse_custom_polygon,
    parse_obj_mesh,
    parse_svg_path,
)
from .transforms import (
    apply_perspective_projection,
    apply_transform,
    build_step_from_spec,
    compose_reversed,
    compose_transforms,
    get_challenges,
    get_quick_presets,
    validate_challenge,
    verify_inverse_undo,
)

router = APIRouter(prefix="/api", tags=["Linear Algebra Graphics Engine"])


# ---------------------------------------------------------------------------
# Serialization Helpers
# ---------------------------------------------------------------------------


def _shape_to_payload(shape: ShapeObject) -> ShapePayload:
    return ShapePayload(
        name=shape.name,
        dim=2 if shape.dim == 2 else 3,
        vertices=shape.vertices.tolist(),
        edges=shape.edges,
        vertex_labels=shape.vertex_labels,
        description=shape.description,
    )


def _array_with_nans_to_list(arr: np.ndarray) -> list[list[float | None]]:
    out: list[list[float | None]] = []
    for row in arr:
        out.append([None if (np.isnan(v) or np.isinf(v)) else float(v) for v in row])
    return out


def _steps_to_response(
    steps: list[RowOpStep],
    aug_col: int | None,
    precision: int = 3,
    tol: float = 1e-10,
) -> list[RowOpStepResponse]:
    return [
        RowOpStepResponse(
            step_num=s.step_num,
            phase=s.phase,
            operation_type=s.operation_type,
            notation=s.notation,
            description=s.description,
            matrix=s.matrix.tolist(),
            latex=format_matrix_latex(s.matrix, aug_col=aug_col, precision=precision, tol=tol),
            flops=s.flops,
        )
        for s in steps
    ]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/shapes", response_model=list[ShapePayload])
def list_shapes(dim: int = Query(default=2, ge=2, le=3)) -> list[ShapePayload]:
    """Return built-in 2D or 3D wireframe shapes."""
    return [_shape_to_payload(s) for s in get_builtin_shapes(dim).values()]


@router.get("/presets", response_model=list[PresetInfo])
def list_presets() -> list[PresetInfo]:
    """Return curated Lay Chapters 1-2 quick demo presets."""
    return [PresetInfo(**p) for p in get_quick_presets()]


@router.post("/parse/polygon", response_model=ShapePayload)
def parse_polygon_endpoint(req: ParsePolygonRequest) -> ShapePayload:
    """Parse custom 2D polygon text into a 3xV homogeneous data matrix D."""
    try:
        shape = parse_custom_polygon(req.text, closed=req.closed, name=req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _shape_to_payload(shape)


@router.post("/parse/svg", response_model=ShapePayload)
def parse_svg_endpoint(req: ParseSvgRequest) -> ShapePayload:
    """Parse 2D SVG markup or path `d` string into a 3xV homogeneous wireframe."""
    try:
        shape = parse_svg_path(req.svg_text, name=req.name, normalize=req.normalize)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _shape_to_payload(shape)


@router.post("/parse/obj", response_model=ShapePayload)
def parse_obj_endpoint(req: ParseObjRequest) -> ShapePayload:
    """Parse 3D Wavefront .obj text into a 4xV homogeneous wireframe."""
    try:
        shape = parse_obj_mesh(req.obj_text, name=req.name, normalize=req.normalize)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _shape_to_payload(shape)


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate_pipeline(req: EvaluateRequest) -> EvaluateResponse:
    """Evaluate a 2D or 3D transformation pipeline strictly using Lay Ch. 1-2 math."""
    dim = req.dim
    builtin = get_builtin_shapes(dim)

    if req.custom_shape is not None:
        if req.custom_shape.dim != dim:
            raise HTTPException(
                status_code=400,
                detail=f"Custom shape dim ({req.custom_shape.dim}) does not match request dim ({dim}).",
            )
        verts = np.asarray(req.custom_shape.vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[0] != dim + 1:
            raise HTTPException(
                status_code=400,
                detail=f"Expected vertices shape ({dim + 1}, V), got {verts.shape}.",
            )
        shape = ShapeObject(
            name=req.custom_shape.name,
            dim=dim,
            vertices=verts,
            edges=req.custom_shape.edges,
            vertex_labels=req.custom_shape.vertex_labels,
            description=req.custom_shape.description,
        )
    else:
        if req.shape_name and req.shape_name in builtin:
            shape = builtin[req.shape_name]
        else:
            shape = next(iter(builtin.values()))

    try:
        steps = [
            build_step_from_spec(dim, s.type, s.params, s.label)
            for s in req.steps
        ]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    M = compose_transforms(steps, dim)
    blocks = partition_homogeneous_matrix(M)
    A_lin = blocks["A"]
    b_vec = blocks["b"]

    D_orig = shape.vertices
    D_trans = apply_transform(M, D_orig)

    linear_diag = analyze_matrix(
        A_lin,
        pivoting=req.pivoting,
        record_steps=(req.trace_target == "rref_A"),
    )
    inv_res = matrix_inverse(
        M,
        pivoting=req.pivoting,
        record_steps=(req.trace_target == "inverse_M"),
    )

    # Non-commutativity comparison
    M_rev = compose_reversed(steps, dim) if len(steps) >= 2 else None
    D_rev = apply_transform(M_rev, D_orig) if M_rev is not None else None
    M_diff = clean_matrix(M - M_rev) if M_rev is not None else None
    max_comm_diff = float(np.max(np.abs(M_diff))) if M_diff is not None else 0.0
    commutes = max_comm_diff <= 1e-8

    # Optional Inverse Undo
    undo_payload: UndoInfoResponse | None = None
    if req.apply_inverse:
        u_info = verify_inverse_undo(
            M,
            D_orig,
            steps=steps,
            pivoting=req.pivoting,
            inv_res=inv_res,
            D_transformed=D_trans,
        )
        undo_payload = UndoInfoResponse(
            is_invertible=u_info["is_invertible"],
            D_restored=u_info["D_restored"].tolist() if u_info["D_restored"] is not None else None,
            max_reconstruction_error=u_info["max_reconstruction_error"],
            product_check_error=u_info["product_check_error"],
            shoes_and_socks_verified=u_info["shoes_and_socks_verified"],
        )

    # Optional 3D Perspective Projection
    persp_payload: PerspectiveInfoResponse | None = None
    if dim == 3 and req.show_perspective:
        p_res = apply_perspective_projection(D_trans, req.camera_d)
        persp_payload = PerspectiveInfoResponse(
            d=p_res["d"],
            P=p_res["P"].tolist(),
            P_latex=format_matrix_latex(p_res["P"], precision=4),
            projected_hom=_array_with_nans_to_list(p_res["projected_hom"]),
            projected_2d=_array_with_nans_to_list(p_res["projected_2d"]),
            w_factors=[float(w) for w in p_res["w_factors"]],
            invalid_vertex_indices=p_res["invalid_vertex_indices"],
            all_valid=p_res["all_valid"],
        )

    # Step-by-step trace
    if req.trace_target == "rref_A":
        tr_rref = linear_diag.rref_result
        trace_payload = TraceResponse(
            target="rref_A",
            pivoting=req.pivoting,
            aug_col=None,
            total_flops=tr_rref.total_flops,
            summary=(
                f"Completed in {len(tr_rref.steps) - 1} elementary row operation(s) "
                f"({tr_rref.total_flops} flops). Pivot columns (1-based): {[c + 1 for c in tr_rref.pivot_cols]}."
            ),
            steps=_steps_to_response(tr_rref.steps, aug_col=None),
        )
    elif req.trace_target == "inverse_A":
        inv_a = matrix_inverse(A_lin, pivoting=req.pivoting, record_steps=True)
        trace_payload = TraceResponse(
            target="inverse_A",
            pivoting=req.pivoting,
            aug_col=A_lin.shape[1],
            total_flops=inv_a.total_flops,
            summary=f"{inv_a.reason} ({inv_a.total_flops} flops).",
            steps=_steps_to_response(inv_a.steps, aug_col=A_lin.shape[1]),
        )
    else:
        trace_payload = TraceResponse(
            target="inverse_M",
            pivoting=req.pivoting,
            aug_col=M.shape[1],
            total_flops=inv_res.total_flops,
            summary=f"{inv_res.reason} ({inv_res.total_flops} flops).",
            steps=_steps_to_response(inv_res.steps, aug_col=M.shape[1]),
        )

    # Optional Span / Ax = b solve
    span_payload: SolveResponse | None = None
    if req.span_query_b is not None:
        if len(req.span_query_b) != dim:
            raise HTTPException(
                status_code=400,
                detail=f"span_query_b must have length {dim}, got {len(req.span_query_b)}.",
            )
        sol = solve_linear_system(
            A_lin,
            np.asarray(req.span_query_b, dtype=np.float64),
            pivoting=req.pivoting,
            record_steps=False,
        )
        span_payload = SolveResponse(
            is_consistent=sol.is_consistent,
            solution_type=sol.solution_type,
            particular=sol.particular.tolist() if sol.particular is not None else None,
            homogeneous_basis=[v.tolist() for v in sol.homogeneous_basis],
            free_vars=sol.free_vars,
            parametric_latex=sol.parametric_latex,
            total_flops=sol.rref_result.total_flops,
        )

    order_tex = (
        " ".join(f"A_{{{i}}}" for i in range(len(steps), 0, -1))
        if steps
        else f"I_{{{dim + 1}}}"
    )

    col_tex = (
        r"\left\{ " + r",\; ".join(format_vector_latex(v) for v in linear_diag.col_basis) + r" \right\}"
        if linear_diag.col_basis
        else r"\{\mathbf{0}\}"
    )
    nul_tex = (
        r"\left\{ " + r",\; ".join(format_vector_latex(v) for v in linear_diag.nul_basis) + r" \right\}"
        if linear_diag.nul_basis
        else r"\{\mathbf{0}\}"
    )

    return EvaluateResponse(
        dim=dim,
        shape=_shape_to_payload(shape),
        steps=[
            StepMatrixInfo(type=s.name, label=s.label, params=s.params, matrix=s.matrix.tolist())
            for s in steps
        ],
        M=M.tolist(),
        M_latex=format_matrix_latex(M, aug_col=dim),
        M_equation_latex=rf"M = {order_tex}",
        M_reversed=M_rev.tolist() if M_rev is not None else None,
        M_reversed_latex=format_matrix_latex(M_rev, aug_col=dim) if M_rev is not None else None,
        M_diff=M_diff.tolist() if M_diff is not None else None,
        M_diff_latex=format_matrix_latex(M_diff) if M_diff is not None else None,
        commutes=commutes,
        commutator_max_diff=max_comm_diff,
        blocks=PartitionedBlocksResponse(
            A=A_lin.tolist(),
            A_latex=format_matrix_latex(A_lin),
            b=b_vec.tolist(),
            b_latex=format_vector_latex(b_vec),
            is_affine=blocks["is_affine"],
        ),
        D_original=D_orig.tolist(),
        D_transformed=D_trans.tolist(),
        D_reversed=D_rev.tolist() if D_rev is not None else None,
        hom_is_invertible=inv_res.is_invertible,
        inverse=InverseInfoResponse(
            is_invertible=inv_res.is_invertible,
            matrix=inv_res.inverse.tolist() if inv_res.inverse is not None else None,
            latex=format_matrix_latex(inv_res.inverse, aug_col=dim) if inv_res.inverse is not None else None,
            reason=inv_res.reason,
            pivoting=inv_res.pivoting,
            total_flops=inv_res.total_flops,
        ),
        undo=undo_payload,
        perspective=persp_payload,
        diagnostics=DiagnosticsResponse(
            shape=linear_diag.shape,
            is_square=linear_diag.is_square,
            rank=linear_diag.rank,
            nullity=linear_diag.nullity,
            rank_theorem_holds=linear_diag.rank_theorem_holds,
            pivot_cols=linear_diag.rref_result.pivot_cols,
            free_cols=linear_diag.rref_result.free_cols,
            col_basis=[v.tolist() for v in linear_diag.col_basis],
            col_basis_latex=col_tex,
            nul_basis=[v.tolist() for v in linear_diag.nul_basis],
            nul_basis_latex=nul_tex,
            columns_linearly_independent=linear_diag.columns_linearly_independent,
            columns_span_rm=linear_diag.columns_span_rm,
            is_one_to_one=linear_diag.is_one_to_one,
            is_onto=linear_diag.is_onto,
            is_invertible=linear_diag.is_invertible,
            dependence_relation=linear_diag.dependence_relation,
            imt_checklist=[IMTClause(**item) for item in linear_diag.imt_checklist],
            geometric_collapse_description=linear_diag.geometric_collapse_description,
        ),
        trace=trace_payload,
        span_solution=span_payload,
    )


@router.post("/solve", response_model=SolveResponse)
def solve_endpoint(req: SolveRequest) -> SolveResponse:
    """Solve Ax = b using from-scratch RREF with selectable pivoting."""
    try:
        A_arr = np.asarray(req.A, dtype=np.float64)
        b_arr = np.asarray(req.b, dtype=np.float64)
        sol = solve_linear_system(A_arr, b_arr, pivoting=req.pivoting, record_steps=False)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SolveResponse(
        is_consistent=sol.is_consistent,
        solution_type=sol.solution_type,
        particular=sol.particular.tolist() if sol.particular is not None else None,
        homogeneous_basis=[v.tolist() for v in sol.homogeneous_basis],
        free_vars=sol.free_vars,
        parametric_latex=sol.parametric_latex,
        total_flops=sol.rref_result.total_flops,
    )


@router.post("/precision-lab", response_model=PrecisionLabResponse)
def precision_lab_endpoint(req: PrecisionLabRequest) -> PrecisionLabResponse:
    """Compare Naive vs. Partial Pivoting rounding stability (Lay Sec 1.2)."""
    try:
        A_arr = np.asarray(req.A, dtype=np.float64)
        b_arr = np.asarray(req.b, dtype=np.float64)
        if A_arr.ndim != 2 or A_arr.shape[0] < 2 or A_arr.shape[1] < 2:
            raise ValueError("Matrix A must be at least 2x2.")
        if b_arr.shape[0] != A_arr.shape[0]:
            raise ValueError("Vector b length must match the number of rows in A.")
        comp = compare_pivoting_precision(A_arr, b_arr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    n_cols = A_arr.shape[1]

    def _pack(entry: dict) -> PivotingRunSummary:
        return PivotingRunSummary(
            is_consistent=entry["is_consistent"],
            solution_type=entry["solution_type"],
            solution=entry["solution"],
            residual_inf=entry["residual_inf"],
            total_flops=entry["total_flops"],
            interchanges=entry["interchanges"],
            step_count=entry["step_count"],
            parametric_latex=entry["parametric_latex"],
            steps=_steps_to_response(entry["steps"], aug_col=n_cols, precision=6, tol=1e-18),
        )

    return PrecisionLabResponse(
        A_latex=format_matrix_latex(A_arr, precision=6, tol=1e-18),
        b_latex=format_vector_latex(b_arr, precision=6, tol=1e-18),
        naive=_pack(comp["naive"]),
        partial=_pack(comp["partial"]),
        insight=comp["insight"],
    )


@router.get("/challenges", response_model=list[ChallengeInfo])
def list_challenges() -> list[ChallengeInfo]:
    """Return interactive Lay Chapters 1-2 mini-challenges."""
    return [ChallengeInfo(**c) for c in get_challenges()]


@router.post("/challenges/{challenge_id}/validate", response_model=ChallengeValidateResponse)
def validate_challenge_endpoint(
    challenge_id: str,
    req: ChallengeValidateRequest,
) -> ChallengeValidateResponse:
    """Validate an active pipeline against a Lay Ch. 1-2 challenge."""
    try:
        steps = [build_step_from_spec(req.dim, s.type, s.params, s.label) for s in req.steps]
        res = validate_challenge(challenge_id, req.dim, steps)
    except ValueError as exc:
        raise HTTPException(status_code=404 if "Unknown challenge_id" in str(exc) else 400, detail=str(exc)) from exc
    return ChallengeValidateResponse(**res)
