"""Tester runtime package.

This package is reserved for the fixed-only online tester flow.
"""

from .baseline_runner import run_tester_baseline
from .case_builder import build_tester_case_from_injector, tester_method_dir
from .context_builder import prepare_shared_target_context_for_tester, prepare_tester_context
from .coverup_loop import run_coverup_guided_suite, run_coverup_preprocess
from .mutation_loop import run_mutation_guided_strengthening
from .suite_runner import run_tester_suite
from .mutation_runner import run_mutation_analysis
from .types import (
    BaselineGenerationResult,
    BaselineRoundResult,
    CoverageGuidedResult,
    CoverageSegment,
    CoverageSnapshot,
    LocalPatchSummary,
    MutationAnalysisResult,
    MutationMutantEntrySummary,
    MutationGuidedResult,
    MutationGuidedRoundResult,
    TesterCase,
    TesterRunResult,
    VariantRoundResult,
    VariantStrengtheningResult,
)
from .variant_runner import run_tester_variant, run_tester_variant_seeded

__all__ = [
    "prepare_tester_context",
    "prepare_shared_target_context_for_tester",
    "build_tester_case_from_injector",
    "tester_method_dir",
    "run_coverup_guided_suite",
    "run_coverup_preprocess",
    "run_tester_baseline",
    "run_tester_variant",
    "run_tester_variant_seeded",
    "run_tester_suite",
    "run_mutation_analysis",
    "run_mutation_guided_strengthening",
    "LocalPatchSummary",
    "TesterCase",
    "BaselineRoundResult",
    "BaselineGenerationResult",
    "CoverageSnapshot",
    "CoverageSegment",
    "CoverageGuidedResult",
    "MutationAnalysisResult",
    "MutationMutantEntrySummary",
    "MutationGuidedRoundResult",
    "MutationGuidedResult",
    "VariantRoundResult",
    "VariantStrengtheningResult",
    "TesterRunResult",
]
