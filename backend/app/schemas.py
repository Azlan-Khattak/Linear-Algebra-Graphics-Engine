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
    steps: list[TransformSpec] = Field(default_factory=list)
    apply_inverse: bool = False
    show_perspective: bool = False
    camera_d: float = Field(default=8.0, gt=0.1, le=100.0)
    pivoting: PivotingLiteral = "partial"
    trace_target: TraceTargetLiteral = "inverse_M"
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
    latex: str
    flops: int


class TraceResponse(BaseModel):
    """Complete elementary row-operation trace."""

    target: TraceTargetLiteral
    pivoting: PivotingLiteral
    aug_col: int | None
    total_flops: int
    summary: str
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
