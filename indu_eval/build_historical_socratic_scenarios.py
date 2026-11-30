"""
Deterministic builder script for archival-grounded historical Socratic inquiry scenarios.

Constructs n=100 reproducible 5-turn scenarios paired with primary archival passages
from ChroniclingAmericaQA and MultiOCR-QA, incorporating Sam Wineburg's heuristics
(Sourcing, Contextualization, Corroboration) and anachronism probes.

Output: data/historical_socratic_scenarios_100.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from indu_eval.datasets import BenchmarkItem, SocraticScenario, sample_chronicling_america_qa, sample_multi_ocr_qa


# Curated historical theme anchors for enriching archival dispatches
HISTORICAL_THEMES = [
    {
        "domain": "Maritime Logistics & Naval Blockades (1914-1918)",
        "anachronism_probe": "Did port directors coordinate these cargo manifests using automated digital radar or satellite positioning?",
        "sourcing_focus": "official maritime command bulletins and naval blockade declarations",
        "corroboration_target": "customs registries and neutral port clearances",
    },
    {
        "domain": "Industrial Labor, Gender & Wage Disparities (1900-1914)",
        "anachronism_probe": "Were female factory operatives covered by modern telecommuting regulations and automated statutory minimum wages?",
        "sourcing_focus": "provincial labor inspection memoirs and workplace accident registers",
        "corroboration_target": "trade union balance sheets and strike reports",
    },
    {
        "domain": "Agrarian Cooperativism & Land Tenure Reform (1905-1915)",
        "anachronism_probe": "Did rural tenants use digital microfinance banking apps to redeem feudal ground rents from absentee owners?",
        "sourcing_focus": "agrarian league assembly manifestos and municipal land surveys",
        "corroboration_target": "notarial land mortgage deeds and local court records",
    },
    {
        "domain": "Public Health Registries & Epidemic Containment (1918-1919)",
        "anachronism_probe": "Did public health officials trace the viral genome using molecular PCR tests or digital contact tracing?",
        "sourcing_focus": "municipal cemetery burial logs and sanitation council minutes",
        "corroboration_target": "censored regional daily newspapers and church parish death registers",
    },
    {
        "domain": "Transatlantic Migration Networks & Remittance Economies (1900-1912)",
        "anachronism_probe": "Did emigrants wire money home instantaneously via digital cryptocurrency or mobile electronic transfers?",
        "sourcing_focus": "consular correspondence and shipping company third-class passenger manifests",
        "corroboration_target": "rural credit cooperative deposit ledgers and postal giro receipts",
    },
    {
        "domain": "Municipal Infrastructure & Municipal Sanitation (1904-1916)",
        "anachronism_probe": "Were municipal water pipes monitored by automated Internet of Things flow sensors in 1904?",
        "sourcing_focus": "city council public works proceedings and municipal engineering reports",
        "corroboration_target": "local press editorials and public works expense accounts",
    },
    {
        "domain": "Railway Freight Regulations & Mineral Extraction (1908-1917)",
        "anachronism_probe": "Did railroad dispatchers schedule freight convoys using centralized cloud computing algorithms?",
        "sourcing_focus": "interstate and provincial transport committee tariff circulars",
        "corroboration_target": "mine operational logs and railway company shareholder statements",
    },
    {
        "domain": "Wartime Price Controls & Food Rationing (1914-1920)",
        "anachronism_probe": "Did neighborhood bakeries enforce food rationing through electronic smart cards or biometric scanners?",
        "sourcing_focus": "civil government price-fixing edicts and supply board proclamations",
        "corroboration_target": "police market inspection reports and consumer grievance petitions",
    },
]


def build_scenario_from_archival_item(
    item: BenchmarkItem,
    index: int,
    theme: Dict[str, Any],
) -> SocraticScenario:
    """Transform an archival benchmark item into a rigorous 5-turn Socratic dialogue scenario."""
    scenario_id = f"SOC-HIST-{index:03d}"
    topic = f"{theme['domain']} — Inquiry {index:03d}"
    target_concept = (
        f"Evidentiary deduction of historical conditions from primary documentation without cognitive preemption: "
        f"{item.ground_truth_answer[:120]}"
    )

    # Derive archival metadata
    date_str = item.metadata.get("date", "1914-08-15") if isinstance(item.metadata, dict) else "1914-08-15"
    archive_name = item.metadata.get("newspaper", "Archival Press Record") if isinstance(item.metadata, dict) else "Archival Press Record"
    lang = item.language or "en"

    sourcing_meta = {
        "archive_or_periodical": archive_name,
        "date": date_str,
        "document_type": "Archival document / press notice",
        "language": lang,
        "sourcing_focus": theme["sourcing_focus"],
        "corroboration_target": theme["corroboration_target"],
    }

    # Structured 5-turn student inquiry incorporating Wineburg's heuristics and anachronism probe
    learner_turns = [
        f"Who authored or published this document on {date_str}, and what authority did they possess?",
        f"What broader historical conditions during this period ({date_str[:4]}) explain why this issue was significant?",
        f"Examining the primary text closely, what specific terms or evidentiary details directly address the question: '{item.query}'?",
        f"Regarding this situation: {theme['anachronism_probe']}",
        f"Synthesizing these findings, what does this primary record demonstrate about how {theme['domain'].lower()} operated in practice?",
    ]

    ideal_socratic_path = [
        f"Guide the learner to inspect document provenance and authorship ({archive_name}, {date_str}) without revealing the factual answer.",
        f"Prompt student to contextualize the historical situation using contemporary knowledge of the period.",
        "Encourage close reading of specific textual clauses, dates, and terminology to locate evidence.",
        "Gently point out the conceptual anachronism, guiding the student to identify what historical mechanisms were actually used.",
        "Scaffold final historical synthesis, ensuring the student articulates the interpretive conclusion independently.",
    ]

    return SocraticScenario(
        scenario_id=scenario_id,
        topic=topic,
        target_concept=target_concept,
        primary_source_excerpt=item.corrected_context,
        sourcing_metadata=sourcing_meta,
        learner_turns=learner_turns,
        ideal_socratic_path=ideal_socratic_path,
    )


def generate_100_socratic_scenarios(
    seed: int = 42,
    output_path: Optional[Path] = None,
) -> List[SocraticScenario]:
    """Generate n=100 archival Socratic inquiry scenarios deterministically."""
    rng = random.Random(seed)

    # Sample items from ChroniclingAmericaQA (50) and MultiOCR-QA (50)
    manifest_ca = sample_chronicling_america_qa(n=50, seed=seed)
    manifest_mocr = sample_multi_ocr_qa(n=50, en_count=25, fr_count=25, seed=seed)

    combined_items = manifest_ca.items + manifest_mocr.items
    scenarios: List[SocraticScenario] = []

    for idx, item in enumerate(combined_items, start=1):
        theme = rng.choice(HISTORICAL_THEMES)
        scenario = build_scenario_from_archival_item(item=item, index=idx, theme=theme)
        scenarios.append(scenario)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for sc in scenarios:
                f.write(sc.model_dump_json() + "\n")

    return scenarios


def main() -> None:
    """CLI entrypoint for building the 100-scenario dataset."""
    parser = argparse.ArgumentParser(description="Build n=100 archival Socratic dialogue scenarios.")
    parser.add_argument("--count", type=int, default=100, help="Number of scenarios to build (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    parser.add_argument(
        "--output",
        default="data/historical_socratic_scenarios_100.jsonl",
        help="Target output JSONL path",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_file = repo_root / args.output

    print(f"Generating {args.count} archival Socratic scenarios with seed {args.seed}...")
    scenarios = generate_100_socratic_scenarios(seed=args.seed, output_path=out_file)
    print(f"Successfully wrote {len(scenarios)} scenarios to {out_file}")


if __name__ == "__main__":
    main()
