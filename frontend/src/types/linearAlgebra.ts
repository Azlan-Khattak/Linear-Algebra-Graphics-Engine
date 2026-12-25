export type Dimension = 2 | 3;
export type PivotingMode = 'partial' | 'naive';
export type TraceTarget = 'rref_A' | 'inverse_A' | 'inverse_M';

export interface TransformSpec {
  id: string;
  type: string;
  label?: string;
  params: Record<string, unknown>;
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
  latex: string;
  flops: number;
}

export interface TraceResponse {
  target: TraceTarget;
  pivoting: PivotingMode;
  aug_col: number | null;
  total_flops: number;
  summary: string;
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
