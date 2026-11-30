"""
Rate-limit-aware multi-provider inference cascade router.

Implements an automated 3-tier failover cascade across zero-cost provider tiers:
  - Tier 1: NVIDIA NIM Primary (e.g., nemotron-3.5-lightning-30b-a3b)
  - Tier 2: NVIDIA NIM DeepSeek (deepseek-ai/deepseek-v4.1-flash routed strictly via NIM)
  - Tier 3: Mistral AI Failover (mistral-small-latest with data-training opt-out)

Includes 30 RPM pacing, exponential backoff on HTTP 429/503, and chaos fault-injection.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.error import HTTPError
import urllib.request

from pydantic import BaseModel, Field

from indu_eval.config import HarnessConfig
from indu_eval.telemetry import eval_span


class ModelTier(BaseModel):
    """Specification of an inference provider tier."""

    name: str
    model: str
    base_url: str
    api_key_env: str
    timeout_seconds: float = 30.0


DEFAULT_TIERS: List[ModelTier] = [
    ModelTier(
        name="Tier 1 (NIM Primary)",
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_NIM_API_KEY",
    ),
    ModelTier(
        name="Tier 2 (NIM DeepSeek)",
        model="deepseek-ai/deepseek-v4.1-flash",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_NIM_API_KEY",
    ),
    ModelTier(
        name="Tier 3 (Mistral Failover)",
        model="mistral-small-latest",
        base_url="https://api.mistral.ai/v1",
        api_key_env="MISTRAL_API_KEY",
    ),
]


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
    """Orchestrates multi-provider failover routing with rate limiting and exponential backoff."""

    def __init__(
        self,
        config: Optional[HarnessConfig] = None,
        tiers: Optional[List[ModelTier]] = None,
        custom_caller: Optional[Callable[[ModelTier, List[Dict[str, str]], float], Dict[str, Any]]] = None,
        require_api_keys: bool = False,
    ):
        self.config = config or HarnessConfig()
        self.tiers = tiers or DEFAULT_TIERS
        self.custom_caller = custom_caller
        self.require_api_keys = require_api_keys
        self._last_request_time = 0.0

        # Validate base URLs against the strict blocklist
        for tier in self.tiers:
            self.config.validate_url_blocklist(tier.base_url)

    def _apply_pacing(self) -> None:
        """Enforce request pacing corresponding to rate_limit_rpm."""
        min_interval = 60.0 / max(self.config.rate_limit_rpm, 1)
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < min_interval:
            sleep_time = min_interval - elapsed
            time.sleep(sleep_time)
        self._last_request_time = time.time()

    def _default_http_call(
        self,
        tier: ModelTier,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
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

        api_key = getattr(self.config, tier.api_key_env.lower(), None) or os.environ.get(tier.api_key_env)
        if self.require_api_keys and not api_key:
            raise ValueError(
                f"Missing API credential: environment variable '{tier.api_key_env}' is not configured for {tier.name}."
            )

        endpoint = f"{tier.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'test-key'}",
        }
        body = {
            "model": tier.model,
            "messages": messages,
            "temperature": temperature,
        }

        req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=tier.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_retries_per_tier: int = 2,
    ) -> CascadeResponse:
        """Execute chat completion with automatic failover across tiers."""
        start_time = time.perf_counter()
        total_attempts = 0
        last_error: Optional[Exception] = None

        with eval_span("llm_cascade_routing", span_kind="LLM") as span:
            for tier_idx, tier in enumerate(self.tiers):
                for retry in range(max_retries_per_tier):
                    total_attempts += 1
                    self._apply_pacing()

                    try:
                        caller = self.custom_caller or self._default_http_call
                        raw_result = caller(tier, messages, temperature)

                        content = raw_result["choices"][0]["message"]["content"]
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
                        is_rate_limit = (
                            isinstance(exc, HTTPError) and exc.code in (429, 503)
                        ) or "429" in str(exc) or "503" in str(exc)

                        if is_rate_limit:
                            # Exponential backoff before next attempt or next tier
                            backoff = min(0.2 * (2**retry), 2.0)
                            time.sleep(backoff)
                            continue
                        else:
                            # Non-retriable error for this tier, advance immediately to next tier
                            break

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            error_msg = f"All cascade tiers exhausted after {total_attempts} attempts. Last error: {last_error}"
            span.set_attribute("llm.failure_reason", error_msg)
            raise RuntimeError(error_msg) from last_error
