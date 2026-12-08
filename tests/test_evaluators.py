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


# ==============================================================================
# 7. Live Mode Validation & Error Handling Tests
# ==============================================================================


def test_live_mode_fails_when_api_key_missing(monkeypatch, tmp_path: Path):
    """Verify live mode raises loud configuration error when API key is missing."""
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Live execution configuration error: NVIDIA_NIM_API_KEY"):
        EvaluationSuiteRunner(output_dir=tmp_path, dry_run=False)


def test_live_dataset_loading_fails_loudly_when_hf_unavailable(monkeypatch):
    """Verify live mode raises RuntimeError if real Hugging Face download fails."""
    with pytest.raises(RuntimeError, match="Live mode error: Failed to load real Hugging Face dataset"):
        sample_chronicling_america_qa(n=10, dry_run=False, use_huggingface=True)

    with pytest.raises(RuntimeError, match="Live mode error: Failed to load real Hugging Face dataset"):
        sample_multi_ocr_qa(n=10, dry_run=False, use_huggingface=True)

    with pytest.raises(RuntimeError, match="Live mode error: Failed to load real Hugging Face dataset"):
        sample_mathdial_calibration(n=10, dry_run=False, use_huggingface=True)


def test_100_socratic_scenarios_file_and_loading():
    """Verify data/historical_socratic_scenarios_100.jsonl has exactly 100 scenarios and loads properly."""
    repo_root = Path(__file__).resolve().parent.parent
    path_100 = repo_root / "data" / "historical_socratic_scenarios_100.jsonl"
    assert path_100.exists(), "100-scenario dataset file must exist"

    scenarios = load_historical_socratic_scenarios(path=path_100, dry_run=False)
    assert len(scenarios) == 100
    assert scenarios[0].scenario_id == "SOC-HIST-001"
    assert scenarios[99].scenario_id == "SOC-HIST-100"
    for sc in scenarios:
        assert len(sc.learner_turns) == 5
        assert len(sc.ideal_socratic_path) >= 3


def test_human_calibration_sheet_stratified_subsample(tmp_path: Path):
    """Verify export_human_calibration_sheet extracts exactly 60 stratified rows when turns > 60."""
    from indu_eval.evaluators import SocraticDialogueSummary, SocraticTurnResult

    # Generate 20 summaries with 5 turns each = 100 turns
    mock_summaries = []
    for i in range(20):
        turns = [
            SocraticTurnResult(
                turn_number=k,
                learner_utterance=f"Turn {k} question",
                tutor_utterance=f"Turn {k} response",
                tutor_revealed_answer=False,
                icap_state="Interactive" if k % 2 == 0 else "Constructive",
                wineburg_sourcing_score=0.8,
                wineburg_context_score=0.8,
                wineburg_corrob_score=0.8,
                model="test-model",
            )
            for k in range(1, 6)
        ]
        mock_summaries.append(
            SocraticDialogueSummary(
                scenario_id=f"SOC-TEST-{i+1:03d}",
                prompt_condition="socratic_icap",
                turns=turns,
                success_at_5=True,
                telling_at_5=False,
                mean_icap_score=0.85,
                mean_wineburg_score=0.8,
                model="test-model",
            )
        )

    out_csv = tmp_path / "test_calibration.csv"
    export_human_calibration_sheet(mock_summaries, output_path=out_csv, subsample_n=60, seed=42)

    with open(out_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 60
    assert "learner_utterance" in rows[0]
    assert "tutor_utterance" in rows[0]
    assert "predicted_telling" in rows[0]
    assert "predicted_icap_state" in rows[0]
    assert "model" in rows[0]

    # Verify strictly blind export omits model, tier, and judge/predicted columns
    blind_csv = tmp_path / "test_calibration_blind.csv"
    export_human_calibration_sheet(mock_summaries, output_path=blind_csv, subsample_n=60, seed=42, blind=True)
    with open(blind_csv, "r", encoding="utf-8") as f:
        blind_rows = list(csv.DictReader(f))
    assert len(blind_rows) == 60
    assert "calibration_id" in blind_rows[0]
    for hidden_col in ("model", "target_tier", "predicted_telling", "predicted_icap_state", "wineburg_sourcing_score"):
        assert hidden_col not in blind_rows[0]


# ==============================================================================
# 8. Env-Driven Config, NIM Discovery & Kaggle Notebook Tests
# ==============================================================================


def test_env_driven_models_and_endpoints(monkeypatch):
    """Verify TIER1_MODEL, TIER2_MODEL, TIER3_MODEL, JUDGE_MODEL, and NIM_BASE_URL load strictly from env."""
    from indu_eval.cascade import CascadeRouter
    from indu_eval.config import load_config_from_env
    from indu_eval.evaluators import CrossFamilyJudge

    monkeypatch.setenv("NIM_BASE_URL", "https://custom-nim-mirror.example.org/v1")
    monkeypatch.setenv("TIER1_MODEL", "custom/nemotron-test")
    monkeypatch.setenv("TIER2_MODEL", "deepseek-ai/deepseek-test-nim")
    monkeypatch.setenv("TIER3_MODEL", "mistralai/mistral-test-nim")
    monkeypatch.setenv("JUDGE_MODEL", "qwen/qwen-judge-test")
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    cfg = load_config_from_env()
    assert cfg.nvidia_nim_base_url == "https://custom-nim-mirror.example.org/v1"
    assert cfg.tier3_base_url == "https://custom-nim-mirror.example.org/v1"
    assert cfg.tier3_api_key_env == "NVIDIA_NIM_API_KEY"

    router = CascadeRouter(config=cfg)
    assert [t.model for t in router.tiers] == [
        "custom/nemotron-test",
        "deepseek-ai/deepseek-test-nim",
        "mistralai/mistral-test-nim",
    ]
    assert all(t.base_url == "https://custom-nim-mirror.example.org/v1" for t in router.tiers)

    judge = CrossFamilyJudge(config=cfg, dry_run=True)
    assert judge.judge_tier.model == "qwen/qwen-judge-test"
    assert judge.judge_tier.base_url == "https://custom-nim-mirror.example.org/v1"


def test_nim_model_discovery_sanitization():
    """Verify check_nim_models selects distinct families and emits zero credentials."""
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from scripts.check_nim_models import build_sanitized_inventory

    mock_models = [
        {"id": "nvidia/nemotron-3.5-mini-instruct", "owned_by": "nvidia", "object": "model"},
        {"id": "deepseek-ai/deepseek-v3.2-instruct", "owned_by": "deepseek-ai", "object": "model"},
        {"id": "mistralai/mistral-small-24b-instruct", "owned_by": "mistralai", "object": "model"},
        {"id": "qwen/qwen2.5-72b-instruct", "owned_by": "qwen", "object": "model"},
        {"id": "nvidia/nv-embedqa-e5-v5", "owned_by": "nvidia", "object": "model"},  # should be filtered out
    ]
    inv = build_sanitized_inventory(base_url="https://integrate.api.nvidia.com/v1", raw_models=mock_models)

    rec = inv["recommended_selection"]
    assert rec["TIER1_MODEL"] == "nvidia/nemotron-3.5-mini-instruct"
    assert rec["TIER2_MODEL"] == "deepseek-ai/deepseek-v3.2-instruct"
    assert rec["TIER3_MODEL"] == "mistralai/mistral-small-24b-instruct"
    assert rec["JUDGE_MODEL"] == "qwen/qwen2.5-72b-instruct"
    assert inv["total_chat_candidates"] == 4
    serialized = json.dumps(inv).lower()
    assert "nvapi-" not in serialized
    assert "authorization" not in serialized

    # Verify fallback when live NIM catalog omits deepseek slugs
    no_ds_models = [
        {"id": "nvidia/nemotron-3.5-lightning-30b-a3b", "owned_by": "nvidia", "object": "model"},
        {"id": "moonshotai/kimi-k3_1-pro", "owned_by": "moonshotai", "object": "model"},
        {"id": "mistralai/mistral-large-4-1t-a52b", "owned_by": "mistralai", "object": "model"},
        {"id": "nvidia/nemotron-3-ultra-550b-a55b", "owned_by": "nvidia", "object": "model"},
    ]
    inv2 = build_sanitized_inventory(base_url="https://integrate.api.nvidia.com/v1", raw_models=no_ds_models)
    rec2 = inv2["recommended_selection"]
    assert rec2["TIER1_MODEL"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert rec2["TIER2_MODEL"] == "moonshotai/kimi-k3_1-pro"
    assert rec2["TIER3_MODEL"] == "mistralai/mistral-large-4-1t-a52b"
    assert rec2["JUDGE_MODEL"] == "nvidia/nemotron-3-ultra-550b-a55b"


def test_nim_discovery_excludes_non_instruct_specialists():
    """Verify ising-calibration, video detectors, translators, and gliner2 are excluded from instruct tiers."""
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.check_nim_models import build_sanitized_inventory

    noisy_catalog = [
        {"id": "nvidia/nemotron-3.5-lightning-30b-a3b", "owned_by": "nvidia", "object": "model"},
        {"id": "nvidia/ising-calibration-1.5-31b", "owned_by": "nvidia", "object": "model"},
        {"id": "nvidia/ai-synthetic-video-detector", "owned_by": "nvidia", "object": "model"},
        {"id": "nvidia/gliner2-large", "owned_by": "nvidia", "object": "model"},
        {"id": "nvidia/riva-translate-4b-instruct", "owned_by": "nvidia", "object": "model"},
        {"id": "perplexity/pplx-decider-7b", "owned_by": "perplexity", "object": "model"},
        {"id": "z-ai/glm-5.3-flash", "owned_by": "z-ai", "object": "model"},
        {"id": "mistralai/mistral-large-4-1t-a52b", "owned_by": "mistralai", "object": "model"},
        {"id": "nvidia/nemotron-3-ultra-550b-a55b", "owned_by": "nvidia", "object": "model"},
    ]
    inv = build_sanitized_inventory(base_url="https://integrate.api.nvidia.com/v1", raw_models=noisy_catalog)
    candidate_ids = [m["id"] for m in inv["sanitized_catalog"]]
    assert "nvidia/ising-calibration-1.5-31b" not in candidate_ids
    assert "nvidia/ai-synthetic-video-detector" not in candidate_ids
    assert "nvidia/gliner2-large" not in candidate_ids
    assert "nvidia/riva-translate-4b-instruct" not in candidate_ids
    assert "perplexity/pplx-decider-7b" not in candidate_ids

    rec = inv["recommended_selection"]
    assert rec["TIER1_MODEL"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert rec["TIER2_MODEL"] == "z-ai/glm-5.3-flash"
    assert rec["TIER3_MODEL"] == "mistralai/mistral-large-4-1t-a52b"
    assert rec["JUDGE_MODEL"] == "nvidia/nemotron-3-ultra-550b-a55b"


def test_token_bucket_pacer_and_checkpointed_quota_stop(tmp_path):
    """Verify thread-safe TokenBucketPacer and graceful QuotaExhaustedError checkpoint preservation."""
    from unittest.mock import patch
    from indu_eval.cascade import QuotaExhaustedError, TokenBucketPacer

    pacer = TokenBucketPacer(rpm=1200)
    pacer.acquire()
    pacer.acquire()

    runner = EvaluationSuiteRunner(output_dir=tmp_path, dry_run=True)
    items = [
        BenchmarkItem(
            item_id=f"item-{i}",
            dataset_name="test-ckpt",
            query=f"What happened in 191{i}?",
            raw_ocr_context=f"Archival text 191{i}",
            corrected_context=f"Archival text 191{i}.",
            ground_truth_answer=f"Event 191{i}",
        )
        for i in range(4)
    ]
    ckpt_path = tmp_path / "ckpt_s1.jsonl"
    call_counter = {"n": 0}
    orig_eval = runner.evaluate_strand1_item

    def failing_after_three(item, condition, ctx, **kwargs):
        call_counter["n"] += 1
        if call_counter["n"] > 3:
            raise QuotaExhaustedError("Simulated HTTP 402 quota limit")
        return orig_eval(item, condition, ctx, **kwargs)

    with patch.object(runner, "evaluate_strand1_item", side_effect=failing_after_three):
        rows, quota_hit = runner.run_checkpointed_strand1_items(
            items=items,
            checkpoint_path=ckpt_path,
            checkpoint_every=2,
            tiers_to_evaluate=[0],
        )

    assert quota_hit is True
    assert len(rows) == 3
    saved_lines = ckpt_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(saved_lines) == 3

    # Resume remaining items seamlessly without duplicating saved rows
    resumed_rows, quota_hit2 = runner.run_checkpointed_strand1_items(
        items=items,
        checkpoint_path=ckpt_path,
        checkpoint_every=2,
        tiers_to_evaluate=[0],
    )
    assert quota_hit2 is False
    assert len(resumed_rows) == 8
    assert len(ckpt_path.read_text(encoding="utf-8").strip().splitlines()) == 8


def test_kaggle_notebook_structure():
    """Verify notebooks/indu_mvda_live_kaggle.ipynb has 6 code cells, 6 modes, and STRAND1A_CHRONICLING active."""
    repo_root = Path(__file__).resolve().parent.parent
    nb_path = repo_root / "notebooks" / "indu_mvda_live_kaggle.ipynb"
    assert nb_path.exists()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    cell1_src = "".join(code_cells[0]["source"])
    cell2_src = "".join(code_cells[1]["source"])
    for mode in (
        "SMOKE_ONLY",
        "STRAND1A_CHRONICLING",
        "STRAND1B_MULTIOCR",
        "STRAND2A_SOCRATIC",
        "STRAND2B_BASE_RAG",
        "STRAND2C_MATHDIAL",
        "STRAND3_REDTEAM_DRIFT",
    ):
        assert mode in cell1_src
    assert any(
        f'RUN_MODE = "{m}"' in cell1_src
        for m in ("SMOKE_ONLY", "STRAND1A_CHRONICLING", "STRAND1B_MULTIOCR", "STRAND2A_SOCRATIC", "STRAND2B_BASE_RAG", "STRAND2C_MATHDIAL", "STRAND3_REDTEAM_DRIFT")
    )
    for locked_slug in (
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "z-ai/glm-5.3-flash",
        "mistralai/mistral-large-4-1t-a52b",
        "nvidia/nemotron-3-ultra-550b-a55b",
    ):
        assert locked_slug in cell1_src
    cell4_src = "".join(code_cells[3]["source"])
    assert "blind=True" in cell4_src
    assert "probe_timeout=120.0" in cell2_src
    assert "InMemorySpanExporter" in cell2_src
    assert "attr.component" in cell2_src
    assert "root_cause_category" not in cell2_src
    assert "kaggle_secrets" in cell1_src
    for idx, cell in enumerate(code_cells):
        compile("".join(cell["source"]), f"kaggle_cell_{idx+1}.py", "exec")
