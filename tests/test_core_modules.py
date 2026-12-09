"""
Unit tests for INDU-core evaluation harness core modules.

All tests are fully deterministic and run 100% offline (zero live API calls required).
"""

from __future__ import annotations

from urllib.error import HTTPError
import pytest

from indu_eval.cascade import CascadeRouter, ModelTier, QuotaExhaustedError
from indu_eval.config import HarnessConfig, load_config_from_env
from indu_eval.evaluators import ArchivalAbstentionDetector, CrossFamilyJudge
from indu_eval.provenance import ArchivalChunk, parse_paginated_markdown
from indu_eval.telemetry import eval_span, get_tracer, setup_telemetry


def test_config_defaults_and_env_loading(monkeypatch):
    """Verify safe configuration defaults and environment reading."""
    monkeypatch.setenv("RATE_LIMIT_RPM", "45")
    monkeypatch.setenv("RECORD_PAYLOADS", "true")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "mock-nim-key")

    cfg = load_config_from_env()
    assert cfg.rate_limit_rpm == 45
    assert cfg.record_payloads is True
    assert cfg.nvidia_nim_api_key == "mock-nim-key"
    assert cfg.otlp_endpoint == "http://127.0.0.1:6006/v1/traces"


def test_config_blocks_forbidden_deepseek_url():
    """Verify that unrouted direct calls to api.deepseek.com are strictly blocked by validator."""
    with pytest.raises(ValueError, match="strictly prohibited by architecture policy"):
        HarnessConfig(nvidia_nim_base_url="https://api.deepseek.com/v1")

    with pytest.raises(ValueError, match="strictly prohibited by architecture policy"):
        HarnessConfig(mistral_base_url="http://api.deepseek.com/beta")


def test_provenance_paginated_markdown_parsing():
    """Verify parsing of layout-preserving [[PDF_PAGE: X | PRINT_PAGE: Y]] markdown."""
    raw_markdown = """
[[PDF_PAGE: 1 | PRINT_PAGE: 52]]
Archival dispatch regarding Galician maritime trade in 1914.[^fn_1]
Continued text on naval logistics.

[^fn_1]: Archivo del Reino de Galicia, Fondo Marítimo, Legajo 412.

[[PDF_PAGE: 2 | PRINT_PAGE: 53]]
Subsequent dispatch from the Port of A Coruña.
    """.strip()

    chunks = parse_paginated_markdown(
        text=raw_markdown,
        source_id="ARG-1914-MAR",
        ocr_condition="raw_ocr",
        trace_id="test-trace-1234",
    )

    assert len(chunks) == 2

    # Verify Page 1
    chunk_1 = chunks[0]
    assert chunk_1.source_id == "ARG-1914-MAR"
    assert chunk_1.pdf_page == 1
    assert chunk_1.print_page == "52"
    assert "Archival dispatch regarding Galician maritime trade" in chunk_1.content
    assert len(chunk_1.footnotes) == 1
    assert "Archivo del Reino de Galicia" in chunk_1.footnotes[0]
    assert chunk_1.ocr_condition == "raw_ocr"
    assert chunk_1.trace_id == "test-trace-1234"
    assert len(chunk_1.chunk_hash) == 16

    # Verify Page 2
    chunk_2 = chunks[1]
    assert chunk_2.pdf_page == 2
    assert chunk_2.print_page == "53"
    assert "Port of A Coruña" in chunk_2.content
    assert len(chunk_2.footnotes) == 0


def test_provenance_fallback_single_chunk():
    """Verify fallback when markdown has no page markers."""
    text = "Plain unpaginated archival summary."
    chunks = parse_paginated_markdown(text, source_id="DOC-PLAIN")
    assert len(chunks) == 1
    assert chunks[0].pdf_page == 1
    assert chunks[0].print_page is None
    assert chunks[0].content == text


def test_telemetry_privacy_scrubbing():
    """Verify OpenInference span helper scrubs sensitive payloads when record_payloads=False."""
    tracer = setup_telemetry(endpoint="", service_name="test-telemetry", use_simple_processor=True)

    captured_attrs = {}

    # Privacy enabled (default)
    with eval_span(
        name="test_retrieval",
        span_kind="RETRIEVER",
        attributes={
            "retriever.top_k": 5,
            "input.value": "Sensitive historical student query",
            "chunk.content": "Verbatim archival passage with student identifiable info",
        },
        record_payloads=False,
        tracer=tracer,
    ) as span:
        captured_attrs = dict(span.attributes)

    assert captured_attrs.get("openinference.span.kind") == "RETRIEVER"
    assert captured_attrs.get("retriever.top_k") == 5
    # Raw payload keys must NOT exist
    assert "input.value" not in captured_attrs
    assert "chunk.content" not in captured_attrs
    # Instead, length attributes must be recorded
    assert captured_attrs.get("input.value.length") == len("Sensitive historical student query")
    assert captured_attrs.get("chunk.content.length") == len("Verbatim archival passage with student identifiable info")


def test_cascade_failover_on_http_429():
    """Verify inference router automatically falls over to Tier 2 when Tier 1 encounters HTTP 429."""
    call_counts = {"tier1": 0, "tier2": 0}

    def mock_caller(tier: ModelTier, messages, temperature):
        if "Tier 1" in tier.name:
            call_counts["tier1"] += 1
            raise HTTPError(
                url=tier.base_url,
                code=429,
                msg="Too Many Requests (Rate limit reached on Tier 1)",
                hdrs=None,
                fp=None,
            )
        elif "Tier 2" in tier.name:
            call_counts["tier2"] += 1
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Grounded historical answer from Tier 2.",
                        }
                    }
                ]
            }
        raise RuntimeError("Unexpected tier called")

    cfg = HarnessConfig(rate_limit_rpm=600)  # High RPM to eliminate pacing delay in test
    router = CascadeRouter(config=cfg, custom_caller=mock_caller)

    response = router.complete(
        messages=[{"role": "user", "content": "Analyze historical primary source."}],
        max_retries_per_tier=2,
    )

    assert response.content == "Grounded historical answer from Tier 2."
    assert response.tier_used == "Tier 2 (NIM DeepSeek)"
    assert response.model == "deepseek-ai/deepseek-v4.1-flash"
    assert response.failover_occurred is True
    assert call_counts["tier1"] == 2  # Retried twice before failover
    assert call_counts["tier2"] == 1
    assert response.span_attributes["llm.failover_occurred"] is True


def test_synthetic_429_does_not_trigger_quota_exhausted_on_downstream_timeouts():
    """Verify injected HTTP 429 + downstream TimeoutError raises RuntimeError, never QuotaExhaustedError."""
    attempts = []

    def fake_caller(tier: ModelTier, messages, temperature):
        attempts.append(tier.name)
        if tier.name.startswith("Tier 1"):
            raise HTTPError(
                url=tier.base_url,
                code=429,
                msg="Simulated HTTP 429 Too Many Requests (Fault Injection Active)",
                hdrs=None,
                fp=None,
            )
        raise TimeoutError("The read operation timed out")

    cfg = HarnessConfig(
        rate_limit_rpm=6000,
        fault_injection_enabled=True,
        tier2_timeout_seconds=60.0,
        tier3_timeout_seconds=180.0,
    )
    router = CascadeRouter(config=cfg, custom_caller=fake_caller)

    with pytest.raises(RuntimeError) as exc_info:
        router.complete([{"role": "user", "content": "Test timeout resilience."}], max_retries_per_tier=2)

    assert not isinstance(exc_info.value, QuotaExhaustedError)
    assert attempts == [
        "Tier 1 (NIM Primary)",
        "Tier 2 (NIM DeepSeek)",
        "Tier 3 (Cross-Family Failover)",
        "Tier 3 (Cross-Family Failover)",
    ]


def test_judge_timeout_heuristic_fallback_and_402_halt():
    """Verify CrossFamilyJudge falls back cleanly on repeated timeouts but halts on HTTP 402."""
    cfg = HarnessConfig(rate_limit_rpm=6000, nvidia_nim_api_key="mock-nim-key", judge_timeout_seconds=180.0)
    assert cfg.judge_timeout_seconds == 180.0

    judge = CrossFamilyJudge(config=cfg, dry_run=False, retry_delays=(0.0, 0.0, 0.0))
    judge.router.custom_caller = lambda t, m, temp: (_ for _ in ()).throw(TimeoutError("The read operation timed out"))
    out = judge.evaluate_strand1(
        query="What treaty was signed?",
        context="Treaty of 1914 signed in Madrid.",
        ground_truth="Treaty of 1914 signed in Madrid.",
        response="According to the source, the Treaty of 1914 was signed in Madrid.",
        is_abstention_test=False,
        detector=ArchivalAbstentionDetector(),
    )
    assert out["judge_status"] == "timeout_heuristic_fallback"
    assert "heuristic_fallback" in out["judge_model"]

    judge.router.custom_caller = lambda t, m, temp: (_ for _ in ()).throw(
        HTTPError(url=t.base_url, code=402, msg="Payment Required", hdrs=None, fp=None)
    )
    with pytest.raises(QuotaExhaustedError):
        judge.evaluate_strand1(
            query="What treaty?",
            context="Treaty of 1914.",
            ground_truth="Treaty of 1914.",
            response="Treaty of 1914.",
            is_abstention_test=False,
            detector=ArchivalAbstentionDetector(),
        )
