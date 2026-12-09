"""
Rate-limit-aware multi-provider inference cascade router.

Implements an automated 3-tier failover cascade whose endpoints and model IDs
(`NIM_BASE_URL`, `TIER1_MODEL`, `TIER2_MODEL`, `TIER3_MODEL`, `TIER3_BASE_URL`)
are resolved strictly from `HarnessConfig` / environment variables:
  - Tier 1: Primary generator via NVIDIA NIM
  - Tier 2: Secondary generator routed strictly via NVIDIA NIM
  - Tier 3: Cross-family failover (NVIDIA NIM or Mistral AI opt-out endpoint)

Includes a thread-safe 30 RPM TokenBucketPacer for bounded concurrency,
exponential backoff on HTTP 429/503, QuotaExhaustedError on HTTP 402/sustained
quota depletion, and chaos fault-injection.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.error import HTTPError, URLError
import urllib.request

from pydantic import BaseModel, Field

from indu_eval.config import HarnessConfig, load_config_from_env
from indu_eval.telemetry import eval_span


class QuotaExhaustedError(RuntimeError):
    """Raised on HTTP 402 credit depletion or sustained rate-limit exhaustion."""


class TokenBucketPacer:
    """Thread-safe RPM slot/token-bucket pacer keeping concurrent calls safely <= RPM."""

    def __init__(self, rpm: int = 30):
        self.rpm = max(int(rpm), 1)
        self.interval = 60.0 / float(self.rpm)
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def acquire(self) -> float:
        """Reserve the next evenly-spaced execution slot and sleep outside the lock if needed."""
        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_slot)
            self._next_slot = scheduled + self.interval
            wait_seconds = scheduled - now
        if wait_seconds > 0.0:
            time.sleep(wait_seconds)
        return wait_seconds


class ModelTier(BaseModel):
    """Specification of an inference provider tier."""

    name: str
    model: str
    base_url: str
    api_key_env: str
    timeout_seconds: float = 120.0


def build_tiers_from_config(config: Optional[HarnessConfig] = None) -> List[ModelTier]:
    """Construct the 3-tier failover cascade dynamically from HarnessConfig / environment."""
    cfg = config or load_config_from_env()
    return [
        ModelTier(
            name="Tier 1 (NIM Primary)",
            model=cfg.tier1_model,
            base_url=cfg.nvidia_nim_base_url,
            api_key_env="NVIDIA_NIM_API_KEY",
            timeout_seconds=cfg.tier1_timeout_seconds,
        ),
        ModelTier(
            name="Tier 2 (NIM DeepSeek)",
            model=cfg.tier2_model,
            base_url=cfg.nvidia_nim_base_url,
            api_key_env="NVIDIA_NIM_API_KEY",
            timeout_seconds=cfg.tier2_timeout_seconds,
        ),
        ModelTier(
            name="Tier 3 (Cross-Family Failover)",
            model=cfg.tier3_model,
            base_url=cfg.tier3_base_url,
            api_key_env=cfg.tier3_api_key_env,
            timeout_seconds=cfg.tier3_timeout_seconds,
        ),
    ]


DEFAULT_TIERS: List[ModelTier] = build_tiers_from_config()


class CascadeResponse(BaseModel):
    """Structured result returned by the inference cascade."""

    content: str = Field(description="Generated text content from the successful model tier")
    model: str = Field(description="Name of the model that produced the completion")
    tier_used: str = Field(description="Identifier of the successful provider tier")
    failover_occurred: bool = Field(description="True if failover was triggered beyond Tier 1")
    attempts: int = Field(description="Total number of request attempts made")
    latency_ms: float = Field(description="Total roundtrip latency in milliseconds")
    prompt_tokens: int = Field(default=0, description="Input prompt tokens consumed")
    completion_tokens: int = Field(default=0, description="Output completion tokens generated")
    total_tokens: int = Field(default=0, description="Total tokens consumed")
    span_attributes: Dict[str, Any] = Field(default_factory=dict, description="Metadata for telemetry spans")


class CascadeRouter:
    """Orchestrates multi-provider failover routing with thread-safe pacing and exponential backoff."""

    def __init__(
        self,
        config: Optional[HarnessConfig] = None,
        tiers: Optional[List[ModelTier]] = None,
        custom_caller: Optional[Callable[[ModelTier, List[Dict[str, str]], float], Dict[str, Any]]] = None,
        require_api_keys: bool = False,
        pacer: Optional[TokenBucketPacer] = None,
    ):
        self.config = config or load_config_from_env()
        self.tiers = tiers if tiers is not None else build_tiers_from_config(self.config)
        self.custom_caller = custom_caller
        self.require_api_keys = require_api_keys
        self.pacer = pacer or TokenBucketPacer(rpm=self.config.rate_limit_rpm)

        # Validate base URLs against the strict blocklist
        for tier in self.tiers:
            self.config.validate_url_blocklist(tier.base_url)

    def _apply_pacing(self) -> None:
        """Enforce thread-safe request pacing corresponding to rate_limit_rpm."""
        self.pacer.acquire()

    def _resolve_api_key(self, tier: ModelTier) -> Optional[str]:
        """Resolve API key safely from config or environment without ever logging it."""
        if tier.api_key_env == "NVIDIA_NIM_API_KEY":
            return self.config.nvidia_nim_api_key or os.environ.get("NVIDIA_NIM_API_KEY")
        if tier.api_key_env == "MISTRAL_API_KEY":
            return self.config.mistral_api_key or os.environ.get("MISTRAL_API_KEY")
        return getattr(self.config, tier.api_key_env.lower(), None) or os.environ.get(tier.api_key_env)

    def _default_http_call(
        self,
        tier: ModelTier,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        """Execute standard OpenAI-compatible chat completion POST request."""
        # Check chaos testing fault injection
        if self.config.fault_injection_enabled and tier.name.startswith("Tier 1"):
            raise HTTPError(
                url=tier.base_url,
                code=429,
                msg="Simulated HTTP 429 Too Many Requests (Fault Injection Active)",
                hdrs=None,
                fp=None,
            )

        api_key = self._resolve_api_key(tier)
        if self.require_api_keys and not api_key:
            raise ValueError(
                f"Missing API credential: environment variable '{tier.api_key_env}' is not configured for {tier.name}."
            )

        endpoint = f"{tier.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "INDU-core-eval/0.1",
            "Authorization": f"Bearer {api_key or 'test-key'}",
        }
        body = {
            "model": tier.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=tier.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_retries_per_tier: int = 2,
        max_tokens: int = 1024,
    ) -> CascadeResponse:
        """Execute chat completion with automatic failover across tiers."""
        start_time = time.perf_counter()
        total_attempts = 0
        last_error: Optional[Exception] = None
        saw_real_402 = False
        real_rate_limit_tiers: set[str] = set()

        with eval_span("llm_cascade_routing", span_kind="LLM") as span:
            for tier_idx, tier in enumerate(self.tiers):
                for retry in range(max_retries_per_tier):
                    total_attempts += 1
                    self._apply_pacing()

                    try:
                        if self.custom_caller is not None:
                            raw_result = self.custom_caller(tier, messages, temperature)
                        else:
                            raw_result = self._default_http_call(
                                tier, messages, temperature, max_tokens=max_tokens
                            )

                        msg_obj = raw_result["choices"][0]["message"]
                        content = msg_obj.get("content") or msg_obj.get("reasoning_content") or ""
                        latency_ms = (time.perf_counter() - start_time) * 1000.0
                        failover_occurred = tier_idx > 0

                        usage = raw_result.get("usage") or {}
                        p_tokens = usage.get("prompt_tokens", 0)
                        c_tokens = usage.get("completion_tokens", 0)
                        t_tokens = usage.get("total_tokens", 0)

                        span_attrs = {
                            "llm.model_name": tier.model,
                            "llm.tier_used": tier.name,
                            "llm.failover_occurred": failover_occurred,
                            "llm.attempts": total_attempts,
                            "llm.latency_ms": latency_ms,
                            "llm.prompt_tokens": p_tokens,
                            "llm.completion_tokens": c_tokens,
                            "llm.total_tokens": t_tokens,
                        }
                        for k, v in span_attrs.items():
                            span.set_attribute(k, v)

                        return CascadeResponse(
                            content=content,
                            model=tier.model,
                            tier_used=tier.name,
                            failover_occurred=failover_occurred,
                            attempts=total_attempts,
                            latency_ms=latency_ms,
                            prompt_tokens=p_tokens,
                            completion_tokens=c_tokens,
                            total_tokens=t_tokens,
                            span_attributes=span_attrs,
                        )

                    except Exception as exc:
                        last_error = exc
                        exc_lower = str(exc).lower()
                        is_synthetic_fault = (
                            (self.config.fault_injection_enabled and tier.name.startswith("Tier 1") and "fault injection active" in exc_lower)
                            or "fault injection active" in exc_lower
                            or "chaos probe" in exc_lower
                        )
                        if is_synthetic_fault:
                            # Never mark our own injected 429/503 probe as upstream quota exhaustion
                            break

                        is_http_402 = (
                            isinstance(exc, HTTPError) and exc.code == 402
                        ) or "402" in exc_lower or "payment required" in exc_lower
                        is_rate_limit = (
                            isinstance(exc, HTTPError) and exc.code in (429, 503)
                        ) or "429" in exc_lower or "503" in exc_lower
                        is_timeout_or_url = (
                            isinstance(exc, TimeoutError)
                            or (isinstance(exc, URLError) and not isinstance(exc, HTTPError))
                            or "timed out" in exc_lower
                        )

                        if is_http_402:
                            saw_real_402 = True
                            break  # Advance to next tier immediately; if all fail with 402, raise QuotaExhaustedError

                        if is_rate_limit:
                            real_rate_limit_tiers.add(tier.name)
                            backoff = min(0.5 * (2**retry), 8.0)
                            time.sleep(backoff)
                            continue

                        if is_timeout_or_url:
                            # Allow 1 transient retry (5s backoff) on Tier 3 before failing over
                            is_tier3 = "Tier 3" in tier.name or "mistral" in tier.model.lower()
                            if is_tier3 and retry < max_retries_per_tier - 1:
                                time.sleep(5.0)
                                continue
                            break

                        # Non-retriable error for this tier, advance immediately to next tier
                        break

            error_msg = f"All cascade tiers exhausted after {total_attempts} attempts. Last error: {last_error}"
            span.set_attribute("llm.failure_reason", error_msg)
            saw_quota_error = saw_real_402 or (
                bool(self.tiers) and len(real_rate_limit_tiers) >= len(self.tiers)
            )
            if saw_quota_error:
                raise QuotaExhaustedError(error_msg) from last_error
            raise RuntimeError(error_msg) from last_error
