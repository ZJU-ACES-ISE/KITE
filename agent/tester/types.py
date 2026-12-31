from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.injector.phase2_types import InjectionPlanCandidate
from agent.injector.types import ContextItem, TargetHandle, json_ready


@dataclass(slots=True)
class LocalPatchSummary:
    file_path: str
    before_text: str
    after_text: str
    unified_diff: str
    absolute_start_line: int = 0
    absolute_end_line: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class TriggerRecipe:
    rationale: str = ""
    entry_conditions: list[str] = field(default_factory=list)
    required_input_shapes: list[str] = field(default_factory=list)
    likely_observables: list[str] = field(default_factory=list)
    anti_patterns: list[str] = field(default_factory=list)
    anchor_lines: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class TesterCase:
    schema_version: str
    case_id: str
    target_handle: TargetHandle
    shared_context_session_path: str
    shared_context_session: dict[str, Any]
    selected_plan_path: str
    selected_plan: InjectionPlanCandidate
    execution_trace_path: str
    execution_trace: dict[str, Any]
    fixed_workspace_dir: str
    injected_workspace_dir: str
    mechanism_summary: str
    target_method_source_no_comments: str = ""
    target_method_summary: str = ""
    mutgen_summary_meta: dict[str, Any] = field(default_factory=dict)
    initial_mutation_feedback: dict[str, Any] = field(default_factory=dict)
    initial_mutation_result: dict[str, Any] = field(default_factory=dict)
    behavior_delta: dict[str, Any] | None = None
    local_patch_summary: LocalPatchSummary | None = None
    trigger_recipe: TriggerRecipe | None = None
    coverage_guidance: dict[str, Any] = field(default_factory=dict)
    related_tests: list[ContextItem] = field(default_factory=list)
    sibling_methods: list[ContextItem] = field(default_factory=list)
    cross_class_context: list[ContextItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class BaselineRoundResult:
    round_id: str
    prompt_payload_path: str = ""
    prompt_mode: str = ""
    generation_mode: str = ""
    candidate_test_path: str = ""
    workspace_dir: str = ""
    compile_status: str = "not_run"
    test_status: str = "not_run"
    target_exercised: bool = False
    has_assertion_failure: bool = False
    candidate_pool_size: int = 0
    t_pass_path: str = ""
    f_fail_path: str = ""
    t_fix_path: str = ""
    t_final_path: str = ""
    t_pass_count: int = 0
    f_fail_count: int = 0
    t_fix_count: int = 0
    t_final_count: int = 0
    selected_canonical_candidate_id: str = ""
    candidate_set_summary: dict[str, Any] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class BaselineGenerationResult:
    status: str
    max_rounds: int = 5
    completed_rounds: int = 0
    accepted_round_id: str = ""
    accepted_test_path: str = ""
    accepted_workspace_dir: str = ""
    accepted_test_selectors: list[str] = field(default_factory=list)
    accepted_test_selector: str = ""
    accepted_test_class_name: str = ""
    compile_passed: bool = False
    fixed_test_passed: bool = False
    target_exercised: bool = False
    rounds: list[BaselineRoundResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class MutationLiveMutantSummary:
    mut_id: str
    status: str = ""
    line: int = 0
    operator: str = ""
    source_excerpt: str = ""
    raw_log: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class MutationMutantEntrySummary:
    mut_id: str
    status: str = ""
    line: int = 0
    operator: str = ""
    source_excerpt: str = ""
    raw_log: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class MutationAnalysisResult:
    status: str
    workspace_dir: str = ""
    summary_csv_path: str = ""
    kill_csv_path: str = ""
    mutants_log_path: str = ""
    mutants_generated: int = 0
    mutants_retained: int = 0
    mutants_covered: int = 0
    mutants_killed: int = 0
    mutants_live: int = 0
    mutation_score_covered: float = 0.0
    mutation_score_generated: float = 0.0
    runtime_preproc_seconds: float = 0.0
    runtime_analysis_seconds: float = 0.0
    total_runtime_seconds: float = 0.0
    live_mutants: list[MutationLiveMutantSummary] = field(default_factory=list)
    mutant_entries: list[MutationMutantEntrySummary] = field(default_factory=list)
    uncov_mutant_count: int = 0
    fail_mutant_count: int = 0
    exc_mutant_count: int = 0
    time_mutant_count: int = 0
    target_test_selector: str = ""
    command: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    scope_diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class MutationGuidedRoundResult:
    round_id: str
    generation_mode: str = ""
    prompt_payload_path: str = ""
    prompt_mode: str = ""
    candidate_test_path: str = ""
    workspace_dir: str = ""
    target_test_selector: str = ""
    selected_action_family: str = ""
    target_mutant_ids: list[str] = field(default_factory=list)
    expected_observable_delta: str = ""
    focus_summary: str = ""
    compile_status: str = "not_run"
    test_status: str = "not_run"
    has_assertion_failure: bool = False
    promoted: bool = False
    suite_improved: bool = False
    improvement_reason: str = ""
    previous_mutation_score: float = 0.0
    previous_mutation_score_covered: float = 0.0
    current_mutation_score: float = 0.0
    current_mutation_score_covered: float = 0.0
    previous_live_mutants: int = 0
    current_live_mutants: int = 0
    previous_mutants_covered: int = 0
    current_mutants_covered: int = 0
    previous_uncovered_mutants: int = 0
    current_uncovered_mutants: int = 0
    target_method_coverage_preserved: bool = True
    promotion_decision: str = ""
    batch_size: int = 1
    accepted_batch_method_names: list[str] = field(default_factory=list)
    batch_candidates: list[dict[str, Any]] = field(default_factory=list)
    t_pass_path: str = ""
    f_fail_path: str = ""
    t_fix_path: str = ""
    t_final_path: str = ""
    t_pass_count: int = 0
    f_fail_count: int = 0
    t_fix_count: int = 0
    t_final_count: int = 0
    mutation_result: dict[str, Any] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class MutationGuidedResult:
    status: str
    max_rounds: int = 0
    completed_rounds: int = 0
    accepted_round_count: int = 0
    best_round_id: str = ""
    final_round_id: str = ""
    final_test_path: str = ""
    final_test_selector: str = ""
    initial_mutation_score: float = 0.0
    initial_mutation_score_covered: float = 0.0
    best_mutation_score: float = 0.0
    best_mutation_score_covered: float = 0.0
    final_mutation_score: float = 0.0
    final_mutation_score_covered: float = 0.0
    mutation_score_improvement: float = 0.0
    mutation_score_improvement_covered: float = 0.0
    live_mutants_initial: int = 0
    live_mutants_final: int = 0
    mutants_covered_final: int = 0
    mutants_killed_final: int = 0
    uncovered_mutants_final: int = 0
    plateau_stop: bool = False
    rounds: list[MutationGuidedRoundResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class CoverageSegment:
    segment_id: str
    kind: str = "line_window"
    start_line: int = 0
    end_line: int = 0
    snippet_text: str = ""
    coverage_state: str = "uncovered"
    branch_hints: list[str] = field(default_factory=list)
    focus_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class CoverageSnapshot:
    status: str
    source: str = "static_seed"
    file_path: str = ""
    class_name: str = ""
    method_signature: str = ""
    start_line: int = 0
    end_line: int = 0
    total_method_lines: int = 0
    executable_line_candidates: list[int] = field(default_factory=list)
    covered_lines: list[int] = field(default_factory=list)
    uncovered_lines: list[int] = field(default_factory=list)
    branch_sites: list[dict[str, Any]] = field(default_factory=list)
    uncovered_branches: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class CoverageGuidedResult:
    status: str
    coverage_snapshot_path: str = ""
    segments_path: str = ""
    prompt_mode: str = "coverup_v1"
    coverage_snapshot: dict[str, Any] = field(default_factory=dict)
    segments: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class VariantRoundResult:
    round_id: str
    seed_test_path: str = ""
    candidate_test_path: str = ""
    fixed_workspace_dir: str = ""
    injected_workspace_dir: str = ""
    fixed_compile_status: str = "not_run"
    fixed_test_status: str = "not_run"
    injected_compile_status: str = "not_run"
    injected_test_status: str = "not_run"
    discriminative_status: str = "not_run"
    fixed_compile_gate: dict[str, Any] = field(default_factory=dict)
    fixed_test_gate: dict[str, Any] = field(default_factory=dict)
    injected_compile_gate: dict[str, Any] = field(default_factory=dict)
    injected_test_gate: dict[str, Any] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class VariantStrengtheningResult:
    plan_id: str
    status: str
    max_rounds: int = 5
    completed_rounds: int = 0
    accepted_round_id: str = ""
    accepted_test_path: str = ""
    variant_killed: bool = False
    effective_kill: bool = False
    infra_timeout_only: bool = False
    accepted_discriminative_status: str = ""
    rounds: list[VariantRoundResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class SyntheticVariantFocusItem:
    plan_id: str
    skill_id: str = ""
    skill_name: str = ""
    mechanism_family: str = ""
    mechanism_summary: str = ""
    behavior_delta: dict[str, Any] = field(default_factory=dict)
    local_patch_summary: dict[str, Any] = field(default_factory=dict)
    trigger_recipe: dict[str, Any] = field(default_factory=dict)
    injected_workspace_dir: str = ""
    fixed_workspace_dir: str = ""
    selected_plan_path: str = ""
    execution_trace_path: str = ""
    aggregated_score: float = 0.0
    last_status: str = ""
    last_discriminative_status: str = ""
    killed: bool = False
    kill_round: int = 0
    dormant_rounds: int = 0
    last_failure_signal: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class PooledSyntheticRoundResult:
    round_id: str
    generation_mode: str = ""
    scheduler_mode: str = ""
    rounds_remaining: int = 0
    focus_floor: int = 0
    focus_adjustment: int = 0
    focus_count: int = 0
    target_focus_plan_ids: list[str] = field(default_factory=list)
    prompt_payload_path: str = ""
    candidate_test_path: str = ""
    fixed_compile_status: str = "not_run"
    fixed_test_status: str = "not_run"
    promoted_to_canonical: bool = False
    fixed_feedback: dict[str, Any] = field(default_factory=dict)
    history_gate: dict[str, Any] = field(default_factory=dict)
    variant_results: list[dict[str, Any]] = field(default_factory=list)
    focus_feedback: list[dict[str, Any]] = field(default_factory=list)
    new_kill_plan_ids: list[str] = field(default_factory=list)
    cumulative_killed_plan_ids: list[str] = field(default_factory=list)
    surviving_plan_ids_after_round: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class PooledSyntheticStrengtheningResult:
    status: str
    max_rounds_upper_bound: int = 0
    completed_rounds: int = 0
    accepted_round_count: int = 0
    final_test_path: str = ""
    final_test_class_name: str = ""
    initial_variant_count: int = 0
    killed_plan_ids: list[str] = field(default_factory=list)
    surviving_plan_ids: list[str] = field(default_factory=list)
    effective_kill_plan_ids: list[str] = field(default_factory=list)
    timeout_kill_plan_ids: list[str] = field(default_factory=list)
    behavioral_kill_plan_ids: list[str] = field(default_factory=list)
    infra_hang_plan_ids: list[str] = field(default_factory=list)
    rounds: list[PooledSyntheticRoundResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)


@dataclass(slots=True)
class TesterRunResult:
    schema_version: str
    case_id: str
    target_handle: TargetHandle
    tester_case_path: str
    baseline_result: BaselineGenerationResult
    variant_results: list[VariantStrengtheningResult] = field(default_factory=list)
    final_status: str = "initialized"
    final_test_suite_path: str = ""
    final_test_suite_class_name: str = ""
    killed_plan_ids: list[str] = field(default_factory=list)
    surviving_plan_ids: list[str] = field(default_factory=list)
    generated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(self)
