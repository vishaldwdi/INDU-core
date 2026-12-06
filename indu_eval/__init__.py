"""
I.N.D.U. (Interactive Neural Dialogue for Universities) - Core Evaluation Harness.

Clean-room research software repository supporting doctoral research at
Universidade de Santiago de Compostela (USC), Department of History.
"""

from __future__ import annotations

from indu_eval.cascade import (
    CascadeResponse,
    CascadeRouter,
    ModelTier,
    QuotaExhaustedError,
    TokenBucketPacer,
    build_tiers_from_config,
)
from indu_eval.config import HarnessConfig, load_config_from_env
from indu_eval.datasets import (
    BenchmarkItem,
    SampleManifest,
    SocraticScenario,
    load_historical_socratic_scenarios,
    sample_chronicling_america_qa,
    sample_mathdial_calibration,
    sample_multi_ocr_qa,
)
from indu_eval.evaluators import (
    ArchivalAbstentionDetector,
    CrossFamilyJudge,
    CrossTierEpistemicDriftCalculator,
    EpistemicDriftReport,
    EvaluationSuiteRunner,
    FailureAttribution,
    JUDGE_TIER,
    SocraticDialogueRunner,
    SocraticDialogueSummary,
    SpanFailureAttributor,
    Strand1MetricResult,
    build_judge_tier_from_config,
    compute_cohens_kappa,
    export_human_calibration_sheet,
)
from indu_eval.provenance import ArchivalChunk, parse_paginated_markdown
from indu_eval.telemetry import eval_span, get_tracer, setup_telemetry

__version__ = "0.1.0"
__author__ = "Vishal Dwivedi"
__license__ = "Apache-2.0"

__all__ = [
    "__version__",
    "__author__",
    "__license__",
    "HarnessConfig",
    "load_config_from_env",
    "ArchivalChunk",
    "parse_paginated_markdown",
    "eval_span",
    "get_tracer",
    "setup_telemetry",
    "CascadeRouter",
    "CascadeResponse",
    "ModelTier",
    "QuotaExhaustedError",
    "TokenBucketPacer",
    "build_tiers_from_config",
    "build_judge_tier_from_config",
    "BenchmarkItem",
    "SocraticScenario",
    "SampleManifest",
    "sample_chronicling_america_qa",
    "sample_multi_ocr_qa",
    "sample_mathdial_calibration",
    "load_historical_socratic_scenarios",
    "ArchivalAbstentionDetector",
    "SocraticDialogueRunner",
    "SocraticDialogueSummary",
    "Strand1MetricResult",
    "compute_cohens_kappa",
    "export_human_calibration_sheet",
    "FailureAttribution",
    "SpanFailureAttributor",
    "EpistemicDriftReport",
    "CrossTierEpistemicDriftCalculator",
    "EvaluationSuiteRunner",
    "CrossFamilyJudge",
    "JUDGE_TIER",
]
