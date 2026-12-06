"""
Sanitized NVIDIA NIM Open-Weight Model Discovery Utility for INDU-core.

Queries `GET https://integrate.api.nvidia.com/v1/models` (or `NIM_BASE_URL/models`)
using `NVIDIA_NIM_API_KEY` from environment variables (never printed, logged, or stored),
filters active open-weight chat/instruct models across distinct architectural families
(NVIDIA Nemotron, DeepSeek/Moonshot/Qwen/Other open-weight on NIM, and Mistral/Llama,
plus a larger cross-family judge candidate), and writes a sanitized JSON inventory without any credentials.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request

from indu_eval.config import HarnessConfig


EXCLUDE_PATTERNS = (
    "embed",
    "rerank",
    "guard",
    "safety",
    "reward",
    "parse",
    "ocr",
    "clip",
    "vision-only",
    "whisper",
    "tts",
    "diffusion",
    "stable-",
    "sdxl",
    "flux",
    "imagen",
    "nvclip",
    "cosmos",
    "streampetr",
    "vila",
)


def _is_chat_instruct_candidate(model_id: str) -> bool:
    low = model_id.lower()
    if any(pat in low for pat in EXCLUDE_PATTERNS):
        return False
    return True


def fetch_nim_models(base_url: str, api_key: str, timeout: float = 30.0) -> List[Dict[str, Any]]:
    """Query OpenAI-compatible /models endpoint on NVIDIA NIM."""
    cfg = HarnessConfig(nvidia_nim_base_url=base_url)
    cfg.validate_url_blocklist(base_url)

    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "INDU-core-model-discovery/0.1",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("data", [])


def select_distinct_family_models(models: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Filter active chat/instruct models into distinct families and recommend 3 tiers + 1 judge."""
    candidates = [m for m in models if _is_chat_instruct_candidate(str(m.get("id", "")))]
    all_ids = sorted([str(m.get("id", "")) for m in candidates if m.get("id")])

    nemotron_models = [mid for mid in all_ids if "nemotron" in mid.lower()]
    deepseek_nim_models = [mid for mid in all_ids if "deepseek" in mid.lower()]
    mistral_llama_models = [
        mid
        for mid in all_ids
        if (
            mid.lower().startswith("mistralai/")
            or mid.lower().startswith("meta/")
            or "llama-3" in mid.lower()
        )
        and "nemotron" not in mid.lower()
    ]
    moonshot_qwen_other_models = [
        mid
        for mid in all_ids
        if mid not in set(nemotron_models)
        and mid not in set(mistral_llama_models)
    ]
    large_judge_candidates = [
        mid
        for mid in all_ids
        if any(tag in mid.lower() for tag in ("550b", "405b", "253b", "ultra", "large", "120b", "72b", "70b", "kimi"))
    ]

    def _pick_preferred(pool: List[str], preferred_substrings: List[str]) -> Optional[str]:
        for sub in preferred_substrings:
            for mid in pool:
                if sub in mid.lower():
                    return mid
        return pool[0] if pool else None

    tier1 = _pick_preferred(
        nemotron_models,
        ["nemotron-3.5-lightning", "nemotron-3-nano", "nemotron-mini", "nemotron-super", "nemotron"],
    )

    # Prefer DeepSeek-on-NIM if listed, else distinct cross-family open-weight tier (Moonshot Kimi / Qwen / GLM / Gemma)
    tier2_pool = deepseek_nim_models if deepseek_nim_models else moonshot_qwen_other_models
    tier2 = _pick_preferred(
        tier2_pool,
        ["deepseek-v4", "deepseek-v3", "deepseek-r1", "kimi-k3", "kimi", "qwen", "glm", "gemma"],
    )

    tier3 = _pick_preferred(
        mistral_llama_models if mistral_llama_models else [m for m in all_ids if m not in {tier1, tier2}],
        ["mistral-small", "mistral-large", "llama-3.3-70b", "llama-3.1-8b", "mixtral", "mistral", "llama"],
    )

    # Select cross-family judge distinct from Tier 1, Tier 2, Tier 3 when possible
    used = {x for x in (tier1, tier2, tier3) if x}
    judge_pool = [m for m in large_judge_candidates if m not in used] or [
        mid for mid in all_ids if mid not in used
    ]
    judge = _pick_preferred(
        judge_pool,
        ["550b", "ultra", "405b", "253b", "mistral-large", "qwen2.5-72b", "70b", "120b"],
    )

    return {
        "filtered_families": {
            "nemotron": nemotron_models,
            "deepseek_nim": deepseek_nim_models,
            "moonshot_qwen_other": moonshot_qwen_other_models,
            "mistral_llama": mistral_llama_models,
            "large_judge_candidates": large_judge_candidates,
        },
        "recommended_selection": {
            "TIER1_MODEL": tier1,
            "TIER2_MODEL": tier2,
            "TIER3_MODEL": tier3,
            "JUDGE_MODEL": judge,
        },
        "sanitized_catalog": [
            {
                "id": m.get("id"),
                "owned_by": m.get("owned_by", "unknown"),
                "object": m.get("object", "model"),
            }
            for m in candidates
        ],
    }


def build_sanitized_inventory(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    raw_models: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build sanitized NIM model inventory dictionary without any credentials."""
    resolved_base_url = (
        base_url
        or os.getenv("NIM_BASE_URL")
        or os.getenv("NVIDIA_NIM_BASE_URL")
        or "https://integrate.api.nvidia.com/v1"
    )
    if raw_models is None:
        resolved_key = api_key or os.getenv("NVIDIA_NIM_API_KEY")
        if not resolved_key:
            raise ValueError(
                "NVIDIA_NIM_API_KEY environment variable is required to query live NVIDIA NIM models."
            )
        raw_models = fetch_nim_models(base_url=resolved_base_url, api_key=resolved_key)

    selection = select_distinct_family_models(raw_models)
    return {
        "provider": "NVIDIA NIM (OpenAI-compatible)",
        "base_url": resolved_base_url,
        "queried_at": datetime.now(timezone.utc).isoformat(),
        "total_raw_models": len(raw_models),
        "total_chat_candidates": len(selection["sanitized_catalog"]),
        "recommended_selection": selection["recommended_selection"],
        "filtered_families": selection["filtered_families"],
        "sanitized_catalog": selection["sanitized_catalog"],
    }


def main() -> None:
    """CLI entrypoint to discover and write sanitized NVIDIA NIM model inventory."""
    parser = argparse.ArgumentParser(description="Discover active open-weight chat models on NVIDIA NIM.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("NIM_BASE_URL") or "https://integrate.api.nvidia.com/v1",
        help="NVIDIA NIM OpenAI-compatible base URL",
    )
    parser.add_argument(
        "--output",
        default="outputs/nim_model_inventory.json",
        help="Path to write sanitized JSON inventory",
    )
    args = parser.parse_args()

    inventory = build_sanitized_inventory(base_url=args.base_url)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)

    print(f"Sanitized NVIDIA NIM inventory saved to {out_path}")
    print(f"Raw models: {inventory['total_raw_models']} | Chat candidates: {inventory['total_chat_candidates']}")
    print("Recommended selection:", json.dumps(inventory["recommended_selection"], indent=2))


if __name__ == "__main__":
    main()
