export type Dimension = 2 | 3;
export type WorkspaceMode = '2d' | '3d' | 'rectangular';
export type PivotingMode = 'partial' | 'naive';
export type TraceTarget = 'rref_A' | 'inverse_A' | 'inverse_M';
export type NonlinearMapType = 'quadratic_y' | 'abs_y' | 'raw_shift';

export type HighlightTarget =
  | { kind: 'column'; col: 0 | 1 | 2 | 'b' }
  | { kind: 'vertex'; index: number }
  | null;

export interface TransformSpec {
  id: string;
  type: string;
  label?: string;
  params: Record<string, unknown>;
  muted?: boolean;
  groupId?: string;
  groupLabel?: string;
}

export interface ShapePayload {
  name: string;
  dim: Dimension;
  vertices: number[][];
  edges: [number, number][];
  vertex_labels: string[];
  description: string;
}

export interface StepMatrixInfo {
  type: string;
  label: string;
  params: Record<string, unknown>;
  matrix: number[][];
}

export interface PartitionedBlocksResponse {
  A: number[][];
  A_latex: string;
  b: number[];
  b_latex: string;
  is_affine: boolean;
}

export interface InverseInfoResponse {
  is_invertible: boolean;
  matrix: number[][] | null;
  latex: string | null;
  reason: string;
  pivoting: PivotingMode;
  total_flops: number;
}

export interface UndoInfoResponse {
  is_invertible: boolean;
  D_restored: number[][] | null;
  max_reconstruction_error: number | null;
  product_check_error: number | null;
  shoes_and_socks_verified: boolean;
}

export interface PerspectiveInfoResponse {
  d: number;
  P: number[][];
  P_latex: string;
  projected_hom: (number | null)[][];
  projected_2d: (number | null)[][];
  w_factors: number[];
  invalid_vertex_indices: number[];
  all_valid: boolean;
}

export interface IMTClause {
  id: string;
  section: string;
  statement: string;
  status: boolean;
}

export interface DiagnosticsResponse {
  shape: [number, number];
  is_square: boolean;
  rank: number;
  nullity: number;
  rank_theorem_holds: boolean;
  pivot_cols: number[];
  free_cols: number[];
  col_basis: number[][];
  col_basis_latex: string;
  nul_basis: number[][];
  nul_basis_latex: string;
  columns_linearly_independent: boolean;
  columns_span_rm: boolean;
  is_one_to_one: boolean;
  is_onto: boolean;
  is_invertible: boolean;
  dependence_relation: string | null;
  imt_checklist: IMTClause[];
  geometric_collapse_description: string;
}

export interface RowOpStepResponse {
  step_num: number;
  phase: string;
  operation_type: string;
  notation: string;
  description: string;
  matrix: number[][];
  matrix_str?: string[][] | null;
  latex: string;
  flops: number;
}

export interface TraceResponse {
  target: TraceTarget;
  pivoting: PivotingMode;
  aug_col: number | null;
  total_flops: number;
  summary: string;
  exact_rational?: boolean;
  steps: RowOpStepResponse[];
}

export interface SolveResponse {
  is_consistent: boolean;
  solution_type: string;
  particular: number[] | null;
  homogeneous_basis: number[][];
  free_vars: number[];
  parametric_latex: string;
  total_flops: number;
}

export interface EvaluateRequestPayload {
  dim: Dimension;
  shape_name?: string;
  custom_shape?: ShapePayload | null;
  steps: Array<{ type: string; label?: string; params: Record<string, unknown> }>;
  apply_inverse: boolean;
  show_perspective: boolean;
  camera_d: number;
  pivoting: PivotingMode;
  trace_target: TraceTarget;
  exact_rational?: boolean;
  span_query_b?: number[] | null;
}

export interface EvaluateResponse {
  dim: Dimension;
  shape: ShapePayload;
  steps: StepMatrixInfo[];
  M: number[][];
  M_latex: string;
  M_equation_latex: string;
  M_reversed: number[][] | null;
  M_reversed_latex: string | null;
  M_diff: number[][] | null;
  M_diff_latex: string | null;
  commutes: boolean;
  commutator_max_diff: number;
  blocks: PartitionedBlocksResponse;
  D_original: number[][];
  D_transformed: number[][];
  D_reversed: number[][] | null;
  hom_is_invertible: boolean;
  inverse: InverseInfoResponse;
  undo: UndoInfoResponse | null;
  perspective: PerspectiveInfoResponse | null;
  diagnostics: DiagnosticsResponse;
  trace: TraceResponse;
  span_solution: SolveResponse | null;
  compute_time_ms?: number;
  total_flops?: number;
}

export interface PresetInfo {
  id: string;
  title: string;
  section: string;
  dim: Dimension;
  shape_name: string;
  description: string;
  apply_inverse: boolean;
  show_perspective: boolean;
  show_basis: boolean;
  show_grid: boolean;
  show_subspaces: boolean;
  overlay_swapped: boolean;
  camera_d: number;
  steps: Array<{ type: string; label?: string; params: Record<string, unknown> }>;
}

export interface ExactRationalSummary {
  is_consistent: boolean;
  solution_type: string;
  solution_str: string[] | null;
  solution_float: number[] | null;
  solution_latex: string;
  naive_error_vs_exact: number | null;
  partial_error_vs_exact: number | null;
}

export interface PivotingRunSummary {
  is_consistent: boolean;
  solution_type: string;
  solution: number[] | null;
  residual_inf: number | null;
  total_flops: number;
  interchanges: number;
  step_count: number;
  parametric_latex: string;
  steps: RowOpStepResponse[];
}

export interface PrecisionLabResponse {
  A_latex: string;
  b_latex: string;
  naive: PivotingRunSummary;
  partial: PivotingRunSummary;
  exact?: ExactRationalSummary | null;
  insight: string;
}

export interface ChallengeInfo {
  id: string;
  title: string;
  section: string;
  dim: Dimension;
  difficulty: string;
  goal: string;
  hint: string;
}

export interface ChallengeValidateResponse {
  challenge_id: string;
  passed: boolean;
  feedback: string;
  details: Record<string, unknown>;
}

// Phase 1 & 2 New API Interfaces

export interface TriangularSolveStepResponse {
  step_num: number;
  phase: string;
  variable: string;
  equation: string;
  value: number;
  flops: number;
}

export interface LUSolveResponse {
  is_singular: boolean;
  b: number[];
  b_latex: string;
  Pb: number[];
  Pb_latex: string;
  y: number[] | null;
  y_latex: string | null;
  x: number[] | null;
  x_latex: string | null;
  residual_inf: number | null;
  flops: number;
  steps: TriangularSolveStepResponse[];
}

export interface LUFlopPoint {
  rhs_count: number;
  repeated_ge_flops: number;
  lu_total_flops: number;
  speedup: number;
}

export interface LUFlopBenchmarkResponse {
  n: number;
  lu_factor_flops: number;
  single_ge_flops: number;
  single_tri_solve_flops: number;
  points: LUFlopPoint[];
}

export interface LUResponse {
  P: number[][];
  P_latex: string;
  L: number[][];
  L_latex: string;
  U: number[][];
  U_latex: string;
  PA_latex: string;
  LU_latex: string;
  row_swaps: number;
  is_singular: boolean;
  pivoting: boolean;
  flops: number;
  reconstruction_error: number;
  solve: LUSolveResponse | null;
  benchmark: LUFlopBenchmarkResponse;
}

export interface ElementaryFactorResponse {
  index: number;
  operation_type: string;
  notation: string;
  geometric_label: string;
  E: number[][];
  E_inv: number[][];
  E_latex: string;
  E_inv_latex: string;
}

export interface ElementaryDecomposeResponse {
  is_invertible: boolean;
  dim: number;
  factors: ElementaryFactorResponse[];
  reconstructed: number[][];
  reconstruction_error: number | null;
  equation_latex: string;
  pipeline_steps: Array<{ type: string; label?: string; params: Record<string, unknown> }>;
}

export interface RectangularResponse {
  mode: '3x2' | '2x3';
  shape: [number, number];
  A: number[][];
  A_latex: string;
  rref: number[][];
  rref_latex: string;
  source_shape_name: string;
  edges: [number, number][];
  vertex_labels: string[];
  source_vertices: number[][];
  mapped_vertices: number[][];
  rank: number;
  nullity: number;
  is_one_to_one: boolean;
  is_onto: boolean;
  pivot_cols: number[];
  free_cols: number[];
  col_basis: number[][];
  col_basis_latex: string;
  nul_basis: number[][];
  nul_basis_latex: string;
  geometric_description: string;
  theorem_note: string;
  target_b: number[] | null;
  target_in_col_space: boolean | null;
  fiber_particular: number[] | null;
  fiber_directions: number[][];
  target_parametric_latex: string | null;
}

export interface IterateFrameResponse {
  power: number;
  vertices: number[][];
  matrix: number[][];
}

export interface EquilibriumResponse {
  has_nontrivial_equilibrium: boolean;
  matrix_minus_I_latex: string;
  nul_basis: number[][];
  nul_basis_latex: string;
  normalized_steady_state: number[] | null;
  normalized_latex: string | null;
  explanation: string;
}

export interface IterateResponse {
  k: number;
  M_k: number[][];
  M_k_latex: string;
  edges: [number, number][];
  vertex_labels: string[];
  frames: IterateFrameResponse[];
  orbits: number[][][];
  equilibrium: EquilibriumResponse | null;
  migration_preset: {
    title: string;
    description: string;
    matrix_2x2: number[][];
    step: { type: string; label: string; params: Record<string, unknown> };
    recommended_k: number;
  };
}

export interface NonlinearCompareResponse {
  map_type: NonlinearMapType;
  label: string;
  formula_latex: string;
  preserves_origin: boolean;
  preserves_additivity: boolean;
  preserves_scaling: boolean;
  preserves_segments: boolean;
  is_linear: boolean;
  origin_image: number[];
  u: number[];
  v: number[];
  u_plus_v: number[];
  T_u: number[];
  T_v: number[];
  T_u_plus_v: number[];
  T_u_add_T_v: number[];
  scalar_c: number;
  T_cu: number[];
  c_T_u: number[];
  segment_original: number[][];
  segment_mapped: number[][];
  grid_lines: number[][][];
}
