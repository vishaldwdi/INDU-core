"""
Configuration and safe environment variable loader for INDU-core evaluation harness.

Enforces zero-hardcoded-secret policy and architectural blocklists
(strictly prohibiting unrouted direct calls to non-compliant endpoints).
"""

from __future__ import annotations

import os
from typing import Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


BLOCKED_DOMAINS = {
    "api.deepseek.com",
}


class HarnessConfig(BaseModel):
    """Execution and environment configuration for I.N.D.U. evaluation harness."""

    # Observability & Telemetry settings
    otlp_endpoint: str = Field(
        default="http://127.0.0.1:6006/v1/traces",
        description="OTLP collector endpoint (Langfuse or Arize Phoenix OSS)",
    )
    record_payloads: bool = Field(
        default=False,
        description="Privacy-by-default flag: exclude raw prompt/response/chunk content from traces",
    )

    # Provider endpoints & credentials
    nvidia_nim_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="NVIDIA NIM OpenAI-compatible API base URL",
    )
    nvidia_nim_api_key: Optional[str] = Field(
        default=None,
        description="NVIDIA NIM API key read securely from environment",
    )

    mistral_base_url: str = Field(
        default="https://api.mistral.ai/v1",
        description="Mistral AI API base URL",
    )
    mistral_api_key: Optional[str] = Field(
        default=None,
        description="Mistral AI API key with data-opt-out verified",
    )

    # Storage & Vector settings
    qdrant_url: Optional[str] = Field(
        default=None,
        description="Qdrant Cloud or local cluster URL",
    )
    qdrant_api_key: Optional[str] = Field(
        default=None,
        description="Qdrant Cloud API key",
    )
    neon_database_url: Optional[str] = Field(
        default=None,
        description="Neon serverless PostgreSQL connection string",
    )

    # Rate limiting & fault injection
    rate_limit_rpm: int = Field(
        default=30,
        ge=1,
        description="Pacing rate limit in requests per minute",
    )
    fault_injection_enabled: bool = Field(
        default=False,
        description="Chaos testing toggle to simulate upstream HTTP 429/503 rate limits",
    )

    @field_validator(
        "nvidia_nim_base_url",
        "mistral_base_url",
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
    return HarnessConfig(
        otlp_endpoint=os.getenv("OTLP_ENDPOINT", "http://127.0.0.1:6006/v1/traces"),
        record_payloads=os.getenv("RECORD_PAYLOADS", "false").lower() in ("1", "true", "yes"),
        nvidia_nim_base_url=os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        nvidia_nim_api_key=os.getenv("NVIDIA_NIM_API_KEY"),
        mistral_base_url=os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        qdrant_url=os.getenv("QDRANT_URL"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY"),
        neon_database_url=os.getenv("NEON_DATABASE_URL"),
        rate_limit_rpm=int(os.getenv("RATE_LIMIT_RPM", "30")),
        fault_injection_enabled=os.getenv("FAULT_INJECTION_ENABLED", "false").lower() in ("1", "true", "yes"),
    )
