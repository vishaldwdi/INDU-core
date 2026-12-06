"""
Sanitized NVIDIA NIM Open-Weight Model Discovery Utility for INDU-core.

Queries `GET https://integrate.api.nvidia.com/v1/models` (or `NIM_BASE_URL/models`)
using `NVIDIA_NIM_API_KEY` from environment variables (never printed, logged, or stored),
filters active open-weight chat/instruct models across distinct architectural families
(NVIDIA Nemotron, GLM/Moonshot/DeepSeek-on-NIM, and Mistral/Llama/open-weight instruct,
plus a larger cross-family judge candidate), excluding vision/embedding/reward/guard/calibration
specialists, and writes a sanitized JSON inventory without any credentials.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError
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
    "ising-calibration",
    "ai-synthetic-video-detector",
    "synthetic-video",
    "gliner2",
    "riva-translate",
    "pplx-decider",
    "-vl-",
    "super-vl",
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
    cross_family_instruct_models = [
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

    # Tier 2: Prefer GLM-5.3-Flash / Kimi-K3.1-Pro (or DeepSeek-on-NIM if listed)
    tier2_pool = deepseek_nim_models + cross_family_instruct_models
    tier2 = _pick_preferred(
        tier2_pool,
        [
            "glm-5.3-flash",
            "glm-",
            "kimi-k3.1-pro",
            "kimi",
            "deepseek-v4",
            "deepseek-v3",
            "deepseek-r1",
            "minimax",
            "step-5",
            "qwen",
        ],
    )

    # Tier 3: Prefer Mistral Large 4 / Llama (or distinct remaining open-weight instruct family)
    tier3_pool = [
        m for m in (mistral_llama_models + cross_family_instruct_models) if m not in {tier1, tier2}
    ]
    tier3 = _pick_preferred(
        tier3_pool,
        [
            "mistral-large-4-1t",
            "mistral-large",
            "mistral-small",
            "llama-3.3-70b",
            "llama-3.1",
            "kimi-k3.1-pro",
            "kimi",
            "minimax",
            "step-5",
            "inkling",
            "gemma-3",
        ],
    )

    # Judge: Ultra 550B (or largest distinct model)
    used = {x for x in (tier1, tier2, tier3) if x}
    judge_pool = [m for m in large_judge_candidates if m not in used] or [
        mid for mid in all_ids if mid not in used
    ]
    judge = _pick_preferred(
        judge_pool,
        ["nemotron-3-ultra-550b", "550b", "ultra", "405b", "253b", "mistral-large", "qwen2.5-72b", "70b"],
    )

    return {
        "filtered_families": {
            "nemotron": nemotron_models,
            "deepseek_nim": deepseek_nim_models,
            "moonshot_qwen_other": cross_family_instruct_models,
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


def probe_chat_model(
    base_url: str,
    api_key: str,
    model_id: str,
    timeout: float = 120.0,
) -> Tuple[bool, float, str]:
    """Probe a single NIM chat model endpoint with a 120s-safe minimal completion."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with one word: OK"}],
            "temperature": 0.0,
            "max_tokens": 32,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return True, latency_ms, "ok"
    except HTTPError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return False, latency_ms, f"http_{exc.code}"
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return False, latency_ms, f"{type(exc).__name__}"


def _verify_selection_live(
    base_url: str,
    api_key: str,
    selection: Dict[str, Any],
    timeout: float = 120.0,
) -> Tuple[Dict[str, Optional[str]], Dict[str, Dict[str, Any]]]:
    """Verify recommended Tier 1/2/3 + Judge live with `timeout`; fall back cleanly on dead/404 slugs."""
    rec = dict(selection["recommended_selection"])
    all_ids = [m["id"] for m in selection["sanitized_catalog"] if m.get("id")]
    probe_results: Dict[str, Dict[str, Any]] = {}

    def _ensure_alive(role: str, preferred: Optional[str], fallback_order: List[str], disallowed: set) -> Optional[str]:
        tried = []
        candidates = ([preferred] if preferred else []) + [
            m for m in fallback_order if m != preferred and m not in disallowed
        ]
        for mid in candidates:
            if not mid or mid in disallowed or mid in tried:
                continue
            tried.append(mid)
            if mid not in probe_results:
                ok, lat, detail = probe_chat_model(base_url, api_key, mid, timeout=timeout)
                probe_results[mid] = {"ok": ok, "latency_ms": lat, "status": detail}
            if probe_results[mid]["ok"]:
                return mid
        return preferred

    used: set = set()
    t1 = _ensure_alive("TIER1_MODEL", rec.get("TIER1_MODEL"), selection["filtered_families"]["nemotron"] + all_ids, used)
    if t1:
        used.add(t1)
    t2_pool = selection["filtered_families"]["deepseek_nim"] + selection["filtered_families"]["moonshot_qwen_other"] + all_ids
    t2 = _ensure_alive("TIER2_MODEL", rec.get("TIER2_MODEL"), t2_pool, used)
    if t2:
        used.add(t2)
    t3_pool = selection["filtered_families"]["mistral_llama"] + selection["filtered_families"]["moonshot_qwen_other"] + all_ids
    t3 = _ensure_alive("TIER3_MODEL", rec.get("TIER3_MODEL"), t3_pool, used)
    if t3:
        used.add(t3)
    judge_pool = selection["filtered_families"]["large_judge_candidates"] + all_ids
    judge = _ensure_alive("JUDGE_MODEL", rec.get("JUDGE_MODEL"), judge_pool, used)

    return {
        "TIER1_MODEL": t1,
        "TIER2_MODEL": t2,
        "TIER3_MODEL": t3,
        "JUDGE_MODEL": judge,
    }, probe_results


def build_sanitized_inventory(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    raw_models: Optional[List[Dict[str, Any]]] = None,
    probe_live: bool = False,
    probe_timeout: float = 120.0,
) -> Dict[str, Any]:
    """Build sanitized NIM model inventory dictionary without any credentials."""
    resolved_base_url = (
        base_url
        or os.getenv("NIM_BASE_URL")
        or os.getenv("NVIDIA_NIM_BASE_URL")
        or "https://integrate.api.nvidia.com/v1"
    )
    resolved_key = api_key or os.getenv("NVIDIA_NIM_API_KEY")
    if raw_models is None:
        if not resolved_key:
            raise ValueError(
                "NVIDIA_NIM_API_KEY environment variable is required to query live NVIDIA NIM models."
            )
        raw_models = fetch_nim_models(base_url=resolved_base_url, api_key=resolved_key)

    selection = select_distinct_family_models(raw_models)
    recommended = selection["recommended_selection"]
    probe_status: Dict[str, Any] = {}
    if probe_live and resolved_key:
        recommended, probe_status = _verify_selection_live(
            resolved_base_url,
            resolved_key,
            selection,
            timeout=probe_timeout,
        )

    return {
        "provider": "NVIDIA NIM (OpenAI-compatible)",
        "base_url": resolved_base_url,
        "queried_at": datetime.now(timezone.utc).isoformat(),
        "probe_timeout_s": probe_timeout if probe_live else None,
        "total_raw_models": len(raw_models),
        "total_chat_candidates": len(selection["sanitized_catalog"]),
        "recommended_selection": recommended,
        "live_probes": probe_status,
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
