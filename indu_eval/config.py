"""
Configuration and safe environment variable loader for INDU-core evaluation harness.

Enforces zero-hardcoded-secret policy, architecture blocklists (strictly prohibiting
unrouted direct calls to non-compliant endpoints), and environment-driven routing
for all endpoints and model identifiers (`NIM_BASE_URL`, `TIER1_MODEL`, `TIER2_MODEL`,
`TIER3_MODEL`, `JUDGE_MODEL`).
"""

from __future__ import annotations

import os
from typing import Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


BLOCKED_DOMAINS = {
    "api.deepseek.com",
}


def _env_nim_base_url() -> str:
    return os.getenv("NIM_BASE_URL") or os.getenv("NVIDIA_NIM_BASE_URL") or "https://integrate.api.nvidia.com/v1"


def _env_tier3_base_url() -> str:
    explicit = os.getenv("TIER3_BASE_URL")
    if explicit:
        return explicit
    if os.getenv("MISTRAL_API_KEY"):
        return os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
    return _env_nim_base_url()


def _env_tier3_api_key_env() -> str:
    explicit = os.getenv("TIER3_API_KEY_ENV")
    if explicit:
        return explicit
    return "MISTRAL_API_KEY" if os.getenv("MISTRAL_API_KEY") else "NVIDIA_NIM_API_KEY"


class HarnessConfig(BaseModel):
    """Execution and environment configuration for I.N.D.U. evaluation harness."""

    # Observability & Telemetry settings
    otlp_endpoint: str = Field(
        default_factory=lambda: os.getenv("OTLP_ENDPOINT", "http://127.0.0.1:6006/v1/traces"),
        description="OTLP collector endpoint (Langfuse or Arize Phoenix OSS)",
    )
    record_payloads: bool = Field(
        default_factory=lambda: os.getenv("RECORD_PAYLOADS", "false").lower() in ("1", "true", "yes"),
        description="Privacy-by-default flag: exclude raw prompt/response/chunk content from traces",
    )

    # Provider endpoints & credentials (strictly env-driven with safe editable defaults)
    nvidia_nim_base_url: str = Field(
        default_factory=_env_nim_base_url,
        description="NVIDIA NIM OpenAI-compatible API base URL (NIM_BASE_URL / NVIDIA_NIM_BASE_URL)",
    )
    nvidia_nim_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("NVIDIA_NIM_API_KEY"),
        description="NVIDIA NIM API key read securely from environment",
    )

    mistral_base_url: str = Field(
        default_factory=lambda: os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
        description="Mistral AI API base URL",
    )
    mistral_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("MISTRAL_API_KEY"),
        description="Mistral AI API key with data-opt-out verified",
    )

    # Dynamic tier & judge model identifiers (overrideable via env vars)
    tier1_model: str = Field(
        default_factory=lambda: os.getenv("TIER1_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        description="Primary Tier 1 generator model ID (env: TIER1_MODEL)",
    )
    tier2_model: str = Field(
        default_factory=lambda: os.getenv("TIER2_MODEL", "deepseek-ai/deepseek-v4.1-flash"),
        description="Secondary Tier 2 failover model ID via NIM (env: TIER2_MODEL)",
    )
    tier3_model: str = Field(
        default_factory=lambda: os.getenv("TIER3_MODEL", "mistral-small-latest"),
        description="Tertiary Tier 3 cross-family failover model ID (env: TIER3_MODEL)",
    )
    tier3_base_url: str = Field(
        default_factory=_env_tier3_base_url,
        description="Base URL for Tier 3 model (defaults to NIM_BASE_URL unless MISTRAL_API_KEY is set)",
    )
    tier3_api_key_env: str = Field(
        default_factory=_env_tier3_api_key_env,
        description="Environment variable holding API key for Tier 3",
    )
    judge_model: str = Field(
        default_factory=lambda: os.getenv("JUDGE_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
        description="Cross-family judge model ID via NIM (env: JUDGE_MODEL)",
    )
    judge_base_url: str = Field(
        default_factory=lambda: os.getenv("JUDGE_BASE_URL") or _env_nim_base_url(),
        description="Base URL for cross-family judge (defaults to NIM_BASE_URL)",
    )

    # Storage & Vector settings
    qdrant_url: Optional[str] = Field(
        default_factory=lambda: os.getenv("QDRANT_URL"),
        description="Qdrant Cloud or local cluster URL",
    )
    qdrant_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("QDRANT_API_KEY"),
        description="Qdrant Cloud API key",
    )
    neon_database_url: Optional[str] = Field(
        default_factory=lambda: os.getenv("NEON_DATABASE_URL"),
        description="Neon serverless PostgreSQL connection string",
    )

    # Rate limiting, concurrency & fault injection
    rate_limit_rpm: int = Field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_RPM", "30")),
        ge=1,
        description="Pacing rate limit in requests per minute",
    )
    max_workers: int = Field(
        default_factory=lambda: int(os.getenv("MAX_WORKERS", "3")),
        ge=1,
        description="Bounded thread pool concurrency (env: MAX_WORKERS)",
    )
    fault_injection_enabled: bool = Field(
        default_factory=lambda: os.getenv("FAULT_INJECTION_ENABLED", "false").lower() in ("1", "true", "yes"),
        description="Chaos testing toggle to simulate upstream HTTP 429/503 rate limits",
    )
    tier1_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("TIER1_TIMEOUT_SECONDS", "120.0")),
        gt=0,
        description="HTTP timeout for Tier 1 completions (env: TIER1_TIMEOUT_SECONDS)",
    )
    tier2_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("TIER2_TIMEOUT_SECONDS", "120.0")),
        gt=0,
        description="HTTP timeout for Tier 2 completions (env: TIER2_TIMEOUT_SECONDS)",
    )
    tier3_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("TIER3_TIMEOUT_SECONDS", "120.0")),
        gt=0,
        description="HTTP timeout for Tier 3 completions (env: TIER3_TIMEOUT_SECONDS)",
    )
    judge_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("JUDGE_TIMEOUT_SECONDS", "180.0")),
        gt=0,
        description="HTTP timeout for CrossFamilyJudge completions (env: JUDGE_TIMEOUT_SECONDS)",
    )

    @property
    def nim_base_url(self) -> str:
        """Canonical alias for NVIDIA NIM OpenAI-compatible base URL."""
        return self.nvidia_nim_base_url

    @field_validator(
        "nvidia_nim_base_url",
        "mistral_base_url",
        "tier3_base_url",
        "judge_base_url",
        "otlp_endpoint",
        "qdrant_url",
        mode="before",
    )
    @classmethod
    def validate_url_blocklist(cls, v: Optional[str]) -> Optional[str]:
        """Validate URL to ensure no forbidden endpoints are accessed directly."""
        if not v:
            return v

        parsed = urlparse(v)
        hostname = (parsed.hostname or "").lower()

        for blocked in BLOCKED_DOMAINS:
            if blocked in hostname or blocked in v.lower():
                raise ValueError(
                    f"Direct calls to '{blocked}' are strictly prohibited by architecture policy. "
                    "Models must be routed strictly through authorized cascades (e.g., NVIDIA NIM)."
                )

        return v


def load_config_from_env() -> HarnessConfig:
    """Load configuration securely from environment variables."""
    return HarnessConfig()
