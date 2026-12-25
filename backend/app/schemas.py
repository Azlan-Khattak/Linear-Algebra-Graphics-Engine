"""Strict Pydantic v2 request/response schemas for the Linear Algebra Graphics API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PivotingLiteral = Literal["partial", "naive"]
TraceTargetLiteral = Literal["rref_A", "inverse_A", "inverse_M"]


class TransformSpec(BaseModel):
    """Single transformation specification sent by the frontend."""

    type: str = Field(..., description="Operation type (rotate, translate, scale, shear, reflect, project, custom, rotate_x/y/z).")
    label: str | None = Field(default=None, description="Optional custom display label.")
    params: dict[str, Any] = Field(default_factory=dict, description="Operation parameters.")


class ShapePayload(BaseModel):
    """Wireframe geometric shape represented by homogeneous Data Matrix D."""

    name: str
    dim: Literal[2, 3]
    vertices: list[list[float]] = Field(..., description="Homogeneous matrix D of shape (dim+1) x V.")
    edges: list[tuple[int, int]]
    vertex_labels: list[str]
    description: str = ""


class EvaluateRequest(BaseModel):
    """Master pipeline evaluation request."""

    dim: Literal[2, 3] = 2
    shape_name: str | None = None
    custom_shape: ShapePayload | None = None
    steps: list[TransformSpec] = Field(default_factory=list, max_length=25)
    apply_inverse: bool = False
    show_perspective: bool = False
    camera_d: float = Field(default=8.0, gt=0.1, le=100.0)
    pivoting: PivotingLiteral = "partial"
    trace_target: TraceTargetLiteral = "inverse_M"
    exact_rational: bool = False
    span_query_b: list[float] | None = None


class StepMatrixInfo(BaseModel):
    """Resolved homogeneous matrix for an individual pipeline step."""

    type: str
    label: str
    params: dict[str, Any]
    matrix: list[list[float]]


class PartitionedBlocksResponse(BaseModel):
    """Sec 2.4 partitioned block form [[A, b], [0^T, 1]]."""

    A: list[list[float]]
    A_latex: str
    b: list[float]
    b_latex: str
    is_affine: bool


class InverseInfoResponse(BaseModel):
    """Sec 2.2 Gauss-Jordan inverse diagnostics."""

    is_invertible: bool
    matrix: list[list[float]] | None
    latex: str | None
    reason: str
    pivoting: PivotingLiteral
    total_flops: int


class UndoInfoResponse(BaseModel):
    """Sec 2.2 Inverse Undo & Shoes-and-Socks verification."""

    is_invertible: bool
    D_restored: list[list[float]] | None
    max_reconstruction_error: float | None
    product_check_error: float | None
    shoes_and_socks_verified: bool


class PerspectiveInfoResponse(BaseModel):
    """Sec 2.7 3D Perspective Projection onto z = 0 from (0, 0, d)."""

    d: float
    P: list[list[float]]
    P_latex: str
    projected_hom: list[list[float | None]]
    projected_2d: list[list[float | None]]
    w_factors: list[float]
    invalid_vertex_indices: list[int]
    all_valid: bool


class IMTClause(BaseModel):
    """Single clause of the Invertible Matrix Theorem (Sec 2.3 & 2.9)."""

    id: str
    section: str
    statement: str
    status: bool


class DiagnosticsResponse(BaseModel):
    """Complete Chapter 1-2 rank, subspace, independence, and IMT diagnostics."""

    shape: tuple[int, int]
    is_square: bool
    rank: int
    nullity: int
    rank_theorem_holds: bool
    pivot_cols: list[int]
    free_cols: list[int]
    col_basis: list[list[float]]
    col_basis_latex: str
    nul_basis: list[list[float]]
    nul_basis_latex: str
    columns_linearly_independent: bool
    columns_span_rm: bool
    is_one_to_one: bool
    is_onto: bool
    is_invertible: bool
    dependence_relation: str | None
    imt_checklist: list[IMTClause]
    geometric_collapse_description: str


class RowOpStepResponse(BaseModel):
    """Single elementary row operation snapshot for step-by-step RREF trace."""

    step_num: int
    phase: str
    operation_type: str
    notation: str
    description: str
    matrix: list[list[float]]
    matrix_str: list[list[str]] | None = None
    latex: str
    flops: int


class TraceResponse(BaseModel):
    """Complete elementary row-operation trace."""

    target: TraceTargetLiteral
    pivoting: PivotingLiteral
    aug_col: int | None
    total_flops: int
    summary: str
    exact_rational: bool = False
    steps: list[RowOpStepResponse]


class SolveResponse(BaseModel):
    """Solution of Ax = b in parametric vector form (Sec 1.3-1.5)."""

    is_consistent: bool
    solution_type: str
    particular: list[float] | None
    homogeneous_basis: list[list[float]]
    free_vars: list[int]
    parametric_latex: str
    total_flops: int


class EvaluateResponse(BaseModel):
    """Full mathematical & geometric evaluation payload."""

    dim: Literal[2, 3]
    shape: ShapePayload
    steps: list[StepMatrixInfo]
    M: list[list[float]]
    M_latex: str
    M_equation_latex: str
    M_reversed: list[list[float]] | None
    M_reversed_latex: str | None
    M_diff: list[list[float]] | None
    M_diff_latex: str | None
    commutes: bool
    commutator_max_diff: float
    blocks: PartitionedBlocksResponse
    D_original: list[list[float]]
    D_transformed: list[list[float]]
    D_reversed: list[list[float]] | None
    hom_is_invertible: bool
    inverse: InverseInfoResponse
    undo: UndoInfoResponse | None
    perspective: PerspectiveInfoResponse | None
    diagnostics: DiagnosticsResponse
    trace: TraceResponse
    span_solution: SolveResponse | None
    compute_time_ms: float = 0.0
    total_flops: int = 0


class SolveRequest(BaseModel):
    """Standalone Ax = b linear system solve request."""

    A: list[list[float]]
    b: list[float]
    pivoting: PivotingLiteral = "partial"


class ParsePolygonRequest(BaseModel):
    text: str
    closed: bool = True
    name: str = "Custom 2D Polygon"


class ParseSvgRequest(BaseModel):
    svg_text: str
    name: str = "Imported SVG Shape"
    normalize: bool = True


class ParseObjRequest(BaseModel):
    obj_text: str
    name: str = "Imported 3D OBJ"
    normalize: bool = True


class PrecisionLabRequest(BaseModel):
    A: list[list[float]]
    b: list[float]
    exact_rational: bool = True


class ExactRationalSummary(BaseModel):
    is_consistent: bool
    solution_type: str
    solution_str: list[str] | None
    solution_float: list[float] | None
    solution_latex: str
    naive_error_vs_exact: float | None
    partial_error_vs_exact: float | None


class PivotingRunSummary(BaseModel):
    is_consistent: bool
    solution_type: str
    solution: list[float] | None
    residual_inf: float | None
    total_flops: int
    interchanges: int
    step_count: int
    parametric_latex: str
    steps: list[RowOpStepResponse]


class PrecisionLabResponse(BaseModel):
    A_latex: str
    b_latex: str
    naive: PivotingRunSummary
    partial: PivotingRunSummary
    exact: ExactRationalSummary | None = None
    insight: str


class PresetInfo(BaseModel):
    id: str
    title: str
    section: str
    dim: Literal[2, 3]
    shape_name: str
    description: str
    apply_inverse: bool
    show_perspective: bool
    show_basis: bool
    show_grid: bool
    show_subspaces: bool
    overlay_swapped: bool
    camera_d: float
    steps: list[TransformSpec]


class ChallengeInfo(BaseModel):
    id: str
    title: str
    section: str
    dim: Literal[2, 3]
    difficulty: str
    goal: str
    hint: str


class ChallengeValidateRequest(BaseModel):
    dim: Literal[2, 3]
    steps: list[TransformSpec] = Field(default_factory=list)


class ChallengeValidateResponse(BaseModel):
    challenge_id: str
    passed: bool
    feedback: str
    details: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Phase 1 New Endpoint Schemas (LU, Elementary, Rectangular, Iterate, Non-Linear)
# ---------------------------------------------------------------------------


class LURequest(BaseModel):
    """PA = LU factorization + optional triangular solve & multi-RHS benchmark (Sec 2.5)."""

    A: list[list[float]] = Field(..., min_length=1, max_length=12)
    b: list[float] | None = None
    pivoting: bool = True
    rhs_counts: list[int] = Field(default_factory=lambda: [1, 10, 50, 100, 250, 500])


class TriangularSolveStepResponse(BaseModel):
    step_num: int
    phase: str
    variable: str
    equation: str
    value: float
    flops: int


class LUSolveResponse(BaseModel):
    is_singular: bool
    b: list[float]
    b_latex: str
    Pb: list[float]
    Pb_latex: str
    y: list[float] | None
    y_latex: str | None
    x: list[float] | None
    x_latex: str | None
    residual_inf: float | None
    flops: int
    steps: list[TriangularSolveStepResponse]


class LUFlopPoint(BaseModel):
    rhs_count: int
    repeated_ge_flops: int
    lu_total_flops: int
    speedup: float


class LUFlopBenchmarkResponse(BaseModel):
    n: int
    lu_factor_flops: int
    single_ge_flops: int
    single_tri_solve_flops: int
    points: list[LUFlopPoint]


class LUResponse(BaseModel):
    P: list[list[float]]
    P_latex: str
    L: list[list[float]]
    L_latex: str
    U: list[list[float]]
    U_latex: str
    PA_latex: str
    LU_latex: str
    row_swaps: int
    is_singular: bool
    pivoting: bool
    flops: int
    reconstruction_error: float
    solve: LUSolveResponse | None
    benchmark: LUFlopBenchmarkResponse


class ElementaryDecomposeRequest(BaseModel):
    """Decompose invertible A into elementary matrices E_i and inverses E_i^-1 (Sec 1.2, 2.2)."""

    A: list[list[float]] = Field(..., min_length=2, max_length=8)


class ElementaryFactorResponse(BaseModel):
    index: int
    operation_type: str
    notation: str
    geometric_label: str
    E: list[list[float]]
    E_inv: list[list[float]]
    E_latex: str
    E_inv_latex: str


class ElementaryDecomposeResponse(BaseModel):
    is_invertible: bool
    dim: int
    factors: list[ElementaryFactorResponse]
    reconstructed: list[list[float]]
    reconstruction_error: float | None
    equation_latex: str
    pipeline_steps: list[TransformSpec]


class RectangularRequest(BaseModel):
    """Cross-dimension rectangular map: 3x2 (R^2 -> R^3) or 2x3 (R^3 -> R^2)."""

    A: list[list[float]]
    shape_name: str | None = None
    source_vertices: list[list[float]] | None = None
    target_b: list[float] | None = None


class RectangularResponse(BaseModel):
    mode: Literal["3x2", "2x3"]
    shape: tuple[int, int]
    A: list[list[float]]
    A_latex: str
    rref: list[list[float]]
    rref_latex: str
    source_shape_name: str
    edges: list[tuple[int, int]]
    vertex_labels: list[str]
    source_vertices: list[list[float]]
    mapped_vertices: list[list[float]]
    rank: int
    nullity: int
    is_one_to_one: bool
    is_onto: bool
    pivot_cols: list[int]
    free_cols: list[int]
    col_basis: list[list[float]]
    col_basis_latex: str
    nul_basis: list[list[float]]
    nul_basis_latex: str
    geometric_description: str
    theorem_note: str
    target_b: list[float] | None
    target_in_col_space: bool | None
    fiber_particular: list[float] | None
    fiber_directions: list[list[float]]
    target_parametric_latex: str | None


class IterateRequest(BaseModel):
    """Compute M^1, ..., M^k via repeated matrix multiplication (Sec 1.10 & 2.1)."""

    dim: Literal[2, 3] = 2
    shape_name: str | None = None
    custom_shape: ShapePayload | None = None
    steps: list[TransformSpec] = Field(default_factory=list, max_length=25)
    matrix: list[list[float]] | None = None
    k: int = Field(default=6, ge=1, le=20)
    compute_equilibrium: bool = True


class IterateFrameResponse(BaseModel):
    power: int
    vertices: list[list[float]]
    matrix: list[list[float]]


class EquilibriumResponse(BaseModel):
    has_nontrivial_equilibrium: bool
    matrix_minus_I_latex: str
    nul_basis: list[list[float]]
    nul_basis_latex: str
    normalized_steady_state: list[float] | None
    normalized_latex: str | None
    explanation: str


class IterateResponse(BaseModel):
    k: int
    M_k: list[list[float]]
    M_k_latex: str
    edges: list[tuple[int, int]]
    vertex_labels: list[str]
    frames: list[IterateFrameResponse]
    orbits: list[list[list[float]]]
    equilibrium: EquilibriumResponse | None
    migration_preset: dict[str, Any]


class NonlinearCompareRequest(BaseModel):
    """Compare non-linear warps against Lay Sec 1.8 linearity axioms."""

    map_type: Literal["quadratic_y", "abs_y", "raw_shift"] = "quadratic_y"
    A: list[list[float]] | None = None
    b: list[float] | None = None


class NonlinearCompareResponse(BaseModel):
    map_type: Literal["quadratic_y", "abs_y", "raw_shift"]
    label: str
    formula_latex: str
    preserves_origin: bool
    preserves_additivity: bool
    preserves_scaling: bool
    preserves_segments: bool
    is_linear: bool
    origin_image: list[float]
    u: list[float]
    v: list[float]
    u_plus_v: list[float]
    T_u: list[float]
    T_v: list[float]
    T_u_plus_v: list[float]
    T_u_add_T_v: list[float]
    scalar_c: float
    T_cu: list[float]
    c_T_u: list[float]
    segment_original: list[list[float]]
    segment_mapped: list[list[float]]
    grid_lines: list[list[list[float]]]
