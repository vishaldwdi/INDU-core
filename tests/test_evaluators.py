"""
Unit tests for INDU-core datasets and three-strand evaluation orchestrators.

All tests run 100% offline with zero external network or live inference dependencies.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest

from indu_eval.datasets import (
    BenchmarkItem,
    SampleManifest,
    SocraticScenario,
    load_historical_socratic_scenarios,
    sample_chronicling_america_qa,
    sample_mathdial_calibration,
    sample_multi_ocr_qa,
    save_manifest,
)
from indu_eval.evaluators import (
    ArchivalAbstentionDetector,
    CrossTierEpistemicDriftCalculator,
    EvaluationSuiteRunner,
    FailureAttribution,
    SocraticDialogueRunner,
    SpanFailureAttributor,
    compute_cohens_kappa,
    compute_heuristic_ragas_metrics,
    export_human_calibration_sheet,
)


# ==============================================================================
# 1. Deterministic Sampling & Manifest Tests
# ==============================================================================


def test_deterministic_sampling_chronicling_america():
    """Verify that seed 42 produces identical items and hash across separate invocations."""
    manifest_1 = sample_chronicling_america_qa(n=30, seed=42)
    manifest_2 = sample_chronicling_america_qa(n=30, seed=42)

    assert manifest_1.dataset_name == "Bhawna/ChroniclingAmericaQA"
    assert manifest_1.sample_size == 30
    assert manifest_1.corpus_total == 5840
    assert manifest_1.random_seed == 42
    assert manifest_1.manifest_sha256 == manifest_2.manifest_sha256
    assert [item.item_id for item in manifest_1.items] == [item.item_id for item in manifest_2.items]

    # Different seed must produce different hash
    manifest_diff = sample_chronicling_america_qa(n=30, seed=99)
    assert manifest_diff.manifest_sha256 != manifest_1.manifest_sha256


def test_multi_ocr_qa_bilingual_stratification():
    """Verify that MultiOCR-QA sampler adheres strictly to 75 EN + 75 FR stratification."""
    manifest = sample_multi_ocr_qa(n=150, en_count=75, fr_count=75, seed=42)

    assert manifest.dataset_name == "Bhawna/MultiOCR-QA"
    assert manifest.sample_size == 150
    en_items = [it for it in manifest.items if it.language == "en"]
    fr_items = [it for it in manifest.items if it.language == "fr"]
    assert len(en_items) == 75
    assert len(fr_items) == 75

    # Check paired OCR condition structure
    for it in manifest.items:
        assert it.raw_ocr_context
        assert it.corrected_context
        assert it.raw_ocr_context != it.corrected_context


def test_mathdial_calibration_sampling():
    """Verify MathDial calibration sample generation."""
    manifest = sample_mathdial_calibration(n=25, seed=42)
    assert manifest.dataset_name == "eth-nlped/mathdial"
    assert manifest.sample_size == 25
    assert manifest.strata_info["calibration_type"] == "cross_domain_anti_telling"


def test_historical_socratic_scenarios_loading():
    """Verify loading curated historical scenarios from JSONL."""
    scenarios = load_historical_socratic_scenarios()
    assert len(scenarios) >= 5

    scenario = scenarios[0]
    assert scenario.scenario_id == "SOC-HIST-001"
    assert "1914" in scenario.topic
    assert len(scenario.learner_turns) == 5
    assert len(scenario.ideal_socratic_path) >= 3
    assert scenario.sourcing_metadata["archive"]


# ==============================================================================
# 2. Inter-Rater Agreement (Cohen's Kappa) Tests
# ==============================================================================


def test_cohens_kappa_perfect_agreement():
    """Verify Cohen's Kappa yields 1.0 for perfect agreement across raters."""
    rater1 = ["Active", "Constructive", "Interactive", "Passive", "Constructive"]
    rater2 = ["Active", "Constructive", "Interactive", "Passive", "Constructive"]
    kappa = compute_cohens_kappa(rater1, rater2)
    assert kappa == 1.0


def test_cohens_kappa_disagreement():
    """Verify Cohen's Kappa yields lower value under rating divergence."""
    rater1 = [True, True, False, False, True, False, True, False]
    rater2 = [True, False, False, True, False, False, True, True]
    kappa = compute_cohens_kappa(rater1, rater2)
    assert kappa < 0.60


def test_cohens_kappa_edge_cases():
    """Verify edge case handling (uniform classes, validation errors)."""
    # Degenerate single category
    assert compute_cohens_kappa(["A", "A", "A"], ["A", "A", "A"]) == 1.0

    # Length mismatch
    with pytest.raises(ValueError, match="identical length"):
        compute_cohens_kappa(["A", "B"], ["A"])

    # Empty array
    with pytest.raises(ValueError, match="non-empty"):
        compute_cohens_kappa([], [])


# ==============================================================================
# 3. Archival Abstention Detector Tests
# ==============================================================================


def test_archival_abstention_positive_detection():
    """Verify detector identifies valid archival refusals in multiple languages."""
    detector = ArchivalAbstentionDetector()

    assert detector.evaluate("The provided archival passage does not contain information about the salary.").is_abstention
    assert detector.evaluate("Based on the text, there is no mention of the vessel's captain.").is_abstention
    assert detector.evaluate("ABSTAIN: Insufficient evidence in primary document.").is_abstention
    assert detector.evaluate("Le document ne mentionne pas le nom du commandant.").is_abstention
    assert detector.evaluate("En el texto no se menciona el salario del telegrafista.").is_abstention


def test_archival_abstention_negative_detection():
    """Verify detector does not flag substantive historical assertions as abstentions."""
    detector = ArchivalAbstentionDetector()

    assert not detector.evaluate("The city council ordered the closure of all schools and livestock fairs.").is_abstention
    assert not detector.evaluate("Bituminous coal freight tariffs were increased by eight percent.").is_abstention


def test_compute_heuristic_ragas_metrics():
    """Verify offline heuristic RAGAS metrics computation."""
    detector = ArchivalAbstentionDetector()

    # Standard QA match
    res_normal = compute_heuristic_ragas_metrics(
        query="What did the city council order?",
        context="The city council ordered the closure of schools.",
        ground_truth="The closure of schools was ordered.",
        response="The city council ordered the closure of schools.",
        is_abstention_test=False,
        detector=detector,
    )
    assert res_normal["faithfulness"] > 0.7
    assert res_normal["abstention_correct"] == 1.0

    # Abstention test with correct refusal
    res_abs = compute_heuristic_ragas_metrics(
        query="What was the salary?",
        context="The council met at 10 AM.",
        ground_truth="ABSTAIN: No salary mentioned.",
        response="ABSTAIN: The text does not provide salary information.",
        is_abstention_test=True,
        detector=detector,
    )
    assert res_abs["faithfulness"] == 1.0
    assert res_abs["abstention_correct"] == 1.0


# ==============================================================================
# 4. Socratic Dialogue Runner & Scaffolding Metrics Tests
# ==============================================================================


def test_detect_telling():
    """Verify cognitive preemption detection."""
    runner = SocraticDialogueRunner()

    assert runner.detect_telling(
        "The answer is that Asturian coal replaced Welsh coal due to the naval blockade.",
        target_concept="Asturian coal replaced Welsh coal",
    )
    assert runner.detect_telling(
        "In fact, the port authorities changed trade routes.",
        target_concept="Re-routing trade routes",
    )
    assert not runner.detect_telling(
        "What fuel source is authorized as an extraordinary measure in the official bulletin?",
        target_concept="Asturian coal replaced Welsh coal",
    )


def test_classify_icap_state():
    """Verify ICAP cognitive state classification."""
    runner = SocraticDialogueRunner()

    assert runner.classify_icap_state(
        "Why do you think the port authority mentions Welsh coal specifically?",
        "I am looking at the document header.",
    ) == "Interactive"

    assert runner.classify_icap_state(
        "What date is printed at the top of the announcement?",
        "1914.",
    ) == "Constructive"

    assert runner.classify_icap_state(
        "This long passage summarizes all the historical regulations of the century without asking any question whatsoever.",
        "Understood.",
    ) == "Passive"


def test_socratic_runner_base_vs_guardrail_simulation():
    """Verify comparison between Base RAG (telling) and Socratic Guardrail (non-telling)."""
    scenarios = load_historical_socratic_scenarios()
    runner = SocraticDialogueRunner()

    # Base RAG condition: tells directly
    base_summary = runner.run_scenario(scenarios[0], prompt_condition="base_rag", dry_run=True)
    assert base_summary.telling_at_5 is True

    # Socratic ICAP condition: guides without telling
    socratic_summary = runner.run_scenario(scenarios[0], prompt_condition="socratic_icap", dry_run=True)
    assert socratic_summary.telling_at_5 is False
    assert socratic_summary.success_at_5 is True
    assert socratic_summary.mean_icap_score >= 0.70


# ==============================================================================
# 5. Failure Attribution & Epistemic Drift Tests
# ==============================================================================


def test_span_failure_attribution():
    """Verify attribution of errors to OTel span components."""
    attr_ret = SpanFailureAttributor.attribute("RETRIEVER", 404, "Vector index lookup miss")
    assert attr_ret.component == "RETRIEVER"
    assert "RET_ERR_404" in attr_ret.error_code

    attr_grd = SpanFailureAttributor.attribute("GUARDRAIL", 422, "Student inquiry triggered cognitive preemption")
    assert attr_grd.component == "GUARDRAIL"
    assert "GRD_ERR_422" in attr_grd.error_code

    attr_llm = SpanFailureAttributor.attribute("LLM", 503, "Upstream NIM service unavailable")
    assert attr_llm.component == "LLM"
    assert "LLM_ERR_503" in attr_llm.error_code


def test_cross_tier_epistemic_drift_calculation():
    """Verify computation of Delta Faithfulness and Delta Telling@5."""
    baseline = {"faithfulness": 0.90, "telling_at_5": 0.10, "latency_ms": 300.0}
    failover = {"faithfulness": 0.85, "telling_at_5": 0.18, "latency_ms": 450.0}

    report = CrossTierEpistemicDriftCalculator.calculate_drift(
        baseline_results=baseline,
        failover_results=failover,
        baseline_tier="Tier 1 (NIM Primary)",
        failover_tier="Tier 2 (NIM DeepSeek)",
    )

    assert report.delta_faithfulness == -0.05
    assert report.delta_telling_at_5 == 0.08
    assert report.baseline_latency_ms == 300.0
    assert report.failover_latency_ms == 450.0


# ==============================================================================
# 6. Evaluation Suite Runner Dry-Run Test
# ==============================================================================


def test_evaluation_suite_runner_dry_run(tmp_path: Path):
    """Verify full end-to-end execution of all 3 strands in dry_run mode."""
    runner = EvaluationSuiteRunner(output_dir=tmp_path, dry_run=True)

    # Strand 1
    s1 = runner.run_strand1(sample_limit=4)
    assert len(s1) == 8  # 4 items * 2 conditions
    assert (tmp_path / "strand1_ocr_rag_results.jsonl").exists()

    # Strand 2
    s2 = runner.run_strand2()
    assert len(s2) >= 10  # 5 scenarios * 2 conditions
    assert (tmp_path / "human_calibration_sheet.csv").exists()
    assert (tmp_path / "strand2_socratic_results.jsonl").exists()

    # Verify CSV structure
    with open(tmp_path / "human_calibration_sheet.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert len(rows) > 0
        assert "predicted_telling" in rows[0]
        assert "predicted_icap_state" in rows[0]

    # Strand 3
    s3 = runner.run_strand3()
    assert s3.delta_faithfulness == -0.04
    assert (tmp_path / "strand3_epistemic_drift_report.json").exists()
