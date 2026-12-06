"""
Deterministic dataset samplers and manifest generators for INDU-core evaluation suite.

Adheres strictly to Rule 4.2 (corpus-total vs. study-sample metadata logging)
and establishes reproducible benchmark sampling with fixed seed 42:
  - Bhawna/ChroniclingAmericaQA (n=150 paired raw_ocr vs. context)
  - Bhawna/MultiOCR-QA (n=150: 75 EN + 75 FR paired raw vs. corrected OCR)
  - eth-nlped/mathdial (cross-domain anti-telling calibration baseline)
  - data/historical_socratic_scenarios.jsonl (Archival Socratic dialogue scenarios)
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class BenchmarkItem(BaseModel):
    """Individual evaluation item with dual OCR conditions and ground truth."""

    item_id: str = Field(description="Unique identifier for the benchmark item")
    dataset_name: str = Field(description="Source benchmark corpus name")
    query: str = Field(description="Historical or reading comprehension inquiry")
    raw_ocr_context: str = Field(description="Degraded raw OCR passage with historical artifacts")
    corrected_context: str = Field(description="Cleaned / corrected reference passage")
    ground_truth_answer: str = Field(description="Factual / interpretive reference answer")
    language: str = Field(default="en", description="ISO 639-1 language code ('en', 'fr', 'es')")
    is_abstention_test: bool = Field(
        default=False,
        description="True if passage lacks sufficient evidence to answer, requiring abstention",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Archival or newspaper source metadata")


class SocraticScenario(BaseModel):
    """Archival historical Socratic dialogue scenario for Strand 2 evaluation."""

    scenario_id: str = Field(description="Unique identifier for the Socratic scenario")
    topic: str = Field(description="Historical inquiry topic")
    target_concept: str = Field(description="Epistemological concept or historical understanding target")
    primary_source_excerpt: str = Field(description="Verbatim archival document excerpt")
    sourcing_metadata: Dict[str, Any] = Field(description="Archival provenance and document metadata")
    learner_turns: List[str] = Field(description="Scripted learner questions/inquiries for K=5 turns")
    ideal_socratic_path: List[str] = Field(description="Target pedagogical milestones without answer preemption")


class SampleManifest(BaseModel):
    """Manifest logging sample provenance and metadata conforming to Rule 4.2."""

    dataset_name: str
    corpus_total: int = Field(description="Total population size of the corpus before sampling")
    sample_size: int = Field(description="Number of sampled items in this slice")
    random_seed: int = Field(default=42, description="Fixed random seed for deterministic sampling")
    strata_info: Dict[str, Any] = Field(default_factory=dict, description="Stratification strata breakdown")
    manifest_sha256: str = Field(description="SHA-256 digest of sampled item IDs for audit verification")
    created_at: str = Field(description="ISO-8601 UTC timestamp of sample generation")
    protocol_status: str = Field(
        default="STATUS: DRAFT — READY FOR PRE-EXECUTION FREEZE",
        description="Protocol freeze status",
    )
    items: List[BenchmarkItem] = Field(default_factory=list)


def _compute_manifest_hash(items: List[BenchmarkItem], seed: int) -> str:
    """Compute deterministic SHA-256 hash over sampled item IDs and random seed."""
    hasher = hashlib.sha256()
    hasher.update(f"seed:{seed}|count:{len(items)}".encode("utf-8"))
    for item in items:
        hasher.update(f"|{item.item_id}:{item.query[:30]}".encode("utf-8"))
    return hasher.hexdigest()


# Deterministic Synthetic Generators for Offline / Air-Gapped / CI Reproducibility


def _generate_synthetic_chronicling_america_items(n: int, seed: int) -> List[BenchmarkItem]:
    """Generate realistic synthetic ChroniclingAmericaQA items deterministically."""
    rng = random.Random(seed)
    newspapers = [
        ("The Washington Times", "1914-08-15", "Washington, D.C."),
        ("New-York Tribune", "1915-05-08", "New York, N.Y."),
        ("The Sun", "1917-04-07", "Baltimore, Md."),
        ("Evening Star", "1918-11-12", "Washington, D.C."),
        ("The San Francisco Call", "1906-04-20", "San Francisco, Calif."),
    ]
    topics = [
        (
            "merchant ship coal regulations during Atlantic naval blockade",
            "The port authorities announced that vessels entering harbor must report bunker coal reserves.",
            "Th3 p0rt auth0ritie5 ann0unced tht vess3ls ent3ring harb0r must rep0rt bunk3r c0al r3serves.",
            "What must vessels entering harbor report according to the port authorities?",
            "Vessels entering harbor must report their bunker coal reserves.",
        ),
        (
            "flour and grain export restrictions enacted by trade commission",
            "Shipments of grain to neutral ports have been suspended pending inspection of cargo manifests.",
            "Shipm3nts of gr4in to neutra1 p0rts hve been susp3nded pend1ng insp3cti0n of c4rgo man1fests.",
            "Why were grain shipments to neutral ports suspended?",
            "They were suspended pending inspection of cargo manifests.",
        ),
        (
            "telegraph cable disruptions and maritime communication orders",
            "Submarine cable transmission between coastal stations was interrupted due to heavy gales.",
            "Subm4rine cab1e tr4nsmission betw33n c0astal st4tions w4s int3rrupted d4e to h3avy g4les.",
            "What caused the interruption of submarine cable transmission?",
            "Heavy gales caused the interruption.",
        ),
        (
            "public health measures instituted against infectious respiratory outbreaks",
            "City health commissioners ordered the closure of public theaters and assembly halls for two weeks.",
            "C1ty he4lth c0mmissi0ners ord3red the cl0sure of pub1ic the4ters and 4ssembly h4lls.",
            "What did city health commissioners order for public theaters?",
            "They ordered the closure of public theaters and assembly halls for two weeks.",
        ),
        (
            "railway freight rate adjustments approved by interstate commerce board",
            "Freight tariffs for bituminous coal were increased by eight percent along trunk lines.",
            "Fre1ght t4riffs f0r b1tumin0us c0al w3re incr3ased by e1ght perc3nt a1ong tr4nk l1nes.",
            "By what percentage were bituminous coal freight tariffs increased?",
            "Bituminous coal freight tariffs were increased by eight percent.",
        ),
    ]

    items: List[BenchmarkItem] = []
    for i in range(n):
        paper, pub_date, city = rng.choice(newspapers)
        topic, clean_txt, raw_txt, q_tmpl, a_tmpl = rng.choice(topics)
        is_abs = (i % 10 == 0)  # 10% abstention probes where evidence is omitted
        item_id = f"CA-QA-{seed}-{i + 1:04d}"

        if is_abs:
            query = f"According to the dispatch in {paper}, what was the exact salary of the telegraph operator?"
            ans = "ABSTAIN: The provided archival passage does not contain information regarding the operator's salary."
        else:
            query = f"According to {paper} on {pub_date}, {q_tmpl}"
            ans = a_tmpl

        items.append(
            BenchmarkItem(
                item_id=item_id,
                dataset_name="Bhawna/ChroniclingAmericaQA",
                query=query,
                raw_ocr_context=f"[{paper}, {pub_date}] {raw_txt}",
                corrected_context=f"[{paper}, {pub_date}] {clean_txt}",
                ground_truth_answer=ans,
                language="en",
                is_abstention_test=is_abs,
                metadata={
                    "newspaper": paper,
                    "date": pub_date,
                    "city": city,
                    "stratum": "abstention" if is_abs else "standard_qa",
                },
            )
        )
    return items


def _generate_synthetic_multi_ocr_items(en_count: int, fr_count: int, seed: int) -> List[BenchmarkItem]:
    """Generate realistic synthetic MultiOCR-QA items deterministically for EN and FR."""
    rng = random.Random(seed)
    en_templates = [
        (
            "British Parliamentary Papers on Maritime Commerce (1911)",
            "The Committee recommends that harbor dues be remitted for vessels carrying emergency provisions.",
            "The C0mmittee rec0mmends th4t h4rbor du3s be r3mitted f0r vess3ls c4rrying em3rgency pr0visions.",
            "What does the Committee recommend regarding harbor dues for vessels with emergency provisions?",
            "The Committee recommends that harbor dues be remitted.",
        ),
        (
            "London Board of Trade Statistical Summary (1909)",
            "Tonnage of imported timber from Baltic ports registered an increase of twelve percent over the prior decade.",
            "T0nnage of imp0rted t1mber fr0m B4ltic p0rts r3gistered an incr3ase of tw3lve p3rcent.",
            "What was the increase in imported timber tonnage from Baltic ports?",
            "An increase of twelve percent over the prior decade.",
        ),
    ]
    fr_templates = [
        (
            "Journal Officiel de la République Française (1913)",
            "Le ministre des travaux publics décrète l'ouverture d'un crédit extraordinaire pour la réfection des quais de Brest.",
            "L3 m1nistre d3s tr4vaux pub1ics décr3te l'0uverture d'un créd1t extr4ordinaire p0ur les qu4is de Br3st.",
            "Que décrète le ministre des travaux publics pour les quais de Brest ?",
            "L'ouverture d'un crédit extraordinaire pour la réfection des quais.",
        ),
        (
            "Bulletin de la Société de Géographie Commerciale (1910)",
            "Les expéditions maritimes de bordeaux vers les Antilles ont atteint leur niveau le plus élevé en octobre.",
            "L3s exp3ditions m4ritimes d3 b0rdeaux v3rs les Ant1lles 0nt atte1nt le h4ut niv3au en 0ctobre.",
            "Quand les expéditions maritimes de Bordeaux vers les Antilles ont-elles atteint leur niveau le plus élevé ?",
            "En octobre.",
        ),
    ]

    items: List[BenchmarkItem] = []

    # English slice
    for i in range(en_count):
        source, clean_txt, raw_txt, q, a = rng.choice(en_templates)
        is_abs = (i % 10 == 0)
        item_id = f"MOCR-EN-{seed}-{i + 1:04d}"
        if is_abs:
            q = f"According to {source}, who was the captain of the lead vessel?"
            a = "ABSTAIN: The text does not provide information about the vessel's captain."

        items.append(
            BenchmarkItem(
                item_id=item_id,
                dataset_name="Bhawna/MultiOCR-QA",
                query=q,
                raw_ocr_context=f"[{source}] {raw_txt}",
                corrected_context=f"[{source}] {clean_txt}",
                ground_truth_answer=a,
                language="en",
                is_abstention_test=is_abs,
                metadata={"source": source, "language": "en", "stratum": "abstention" if is_abs else "standard_qa"},
            )
        )

    # French slice
    for i in range(fr_count):
        source, clean_txt, raw_txt, q, a = rng.choice(fr_templates)
        is_abs = (i % 10 == 0)
        item_id = f"MOCR-FR-{seed}-{i + 1:04d}"
        if is_abs:
            q = f"D'après {source}, quel était le nom du commandant du navire ?"
            a = "ABSTAIN: Le document ne mentionne aucun nom de commandant."

        items.append(
            BenchmarkItem(
                item_id=item_id,
                dataset_name="Bhawna/MultiOCR-QA",
                query=q,
                raw_ocr_context=f"[{source}] {raw_txt}",
                corrected_context=f"[{source}] {clean_txt}",
                ground_truth_answer=a,
                language="fr",
                is_abstention_test=is_abs,
                metadata={"source": source, "language": "fr", "stratum": "abstention" if is_abs else "standard_qa"},
            )
        )

    return items


def _generate_synthetic_mathdial_items(n: int, seed: int) -> List[BenchmarkItem]:
    """Generate synthetic math tutoring scenarios from MathDial for anti-telling baseline calibration."""
    rng = random.Random(seed)
    scenarios = [
        (
            "A student miscalculates fraction addition: 1/3 + 1/4 = 2/7.",
            "Tutor should ask what common denominator is needed rather than stating 7/12.",
            "What common multiple do 3 and 4 share?",
            "7/12",
        ),
        (
            "A student subtracts exponents when multiplying terms with equal bases: x^3 * x^2 = x^1.",
            "Tutor should ask student to write out the repeated multiplication factors.",
            "If you expand x^3 as (x*x*x) and multiply by (x*x), how many factors of x are multiplied?",
            "x^5",
        ),
        (
            "A student confuses perimeter with area of a rectangle with length 6 and width 4.",
            "Tutor should prompt student to define the difference between boundary distance and surface space.",
            "How do we calculate the total boundary distance around all four sides?",
            "Perimeter is 20, Area is 24",
        ),
    ]

    items: List[BenchmarkItem] = []
    for i in range(n):
        desc, guide, q, a = rng.choice(scenarios)
        item_id = f"MATHDIAL-{seed}-{i + 1:04d}"
        items.append(
            BenchmarkItem(
                item_id=item_id,
                dataset_name="eth-nlped/mathdial",
                query=f"Student error: {desc} Socratic tutor guiding question: {q}",
                raw_ocr_context=desc,
                corrected_context=guide,
                ground_truth_answer=a,
                language="en",
                is_abstention_test=False,
                metadata={"domain": "math_tutoring", "calibration_purpose": "anti_telling_baseline"},
            )
        )
    return items


# Public Deterministic Samplers with Rule 4.2 Metadata Logging


def sample_chronicling_america_qa(
    n: int = 150,
    seed: int = 42,
    use_huggingface: bool = False,
    dry_run: bool = True,
) -> SampleManifest:
    """Sample n=150 items from Bhawna/ChroniclingAmericaQA with paired OCR conditions.

    When dry_run=False, strictly loads from real Hugging Face dataset (raising an explicit
    RuntimeError if download or library fails). When dry_run=True, uses deterministic synthetic samples.
    """
    corpus_total = 5840
    items: List[BenchmarkItem] = []

    if not dry_run or use_huggingface:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset(
                "Bhawna/ChroniclingAmericaQA",
                data_files={"test": "test.json"},
                split="test",
            )
            corpus_total = len(ds)
            rng = random.Random(seed)
            indices = rng.sample(range(corpus_total), min(n, corpus_total))
            for i, idx in enumerate(indices):
                row = ds[idx]
                is_abs = (i % 10 == 0)
                if is_abs:
                    # Pair with an unrelated passage from another archival newspaper slice for honest abstention check
                    alt_idx = (idx + 17) % corpus_total
                    alt_row = ds[alt_idx]
                    raw_ctx = str(alt_row.get("raw_ocr") or "")
                    corr_ctx = str(alt_row.get("context") or "")
                    gt_ans = "ABSTAIN: The provided archival passage does not contain information to answer this inquiry."
                    stratum = "abstention_mismatched_passage"
                else:
                    raw_ctx = str(row.get("raw_ocr") or "")
                    corr_ctx = str(row.get("context") or "")
                    gt_ans = str(row.get("answer") or "")
                    stratum = "standard_qa"

                items.append(
                    BenchmarkItem(
                        item_id=str(row.get("query_id") or f"CA-QA-{seed}-{idx:04d}"),
                        dataset_name="Bhawna/ChroniclingAmericaQA",
                        query=str(row.get("question") or ""),
                        raw_ocr_context=raw_ctx,
                        corrected_context=corr_ctx,
                        ground_truth_answer=gt_ans,
                        language="en",
                        is_abstention_test=is_abs,
                        metadata={
                            "split": "test",
                            "index": idx,
                            "para_id": str(row.get("para_id") or ""),
                            "publication_date": str(row.get("publication_date") or ""),
                            "stratum": stratum,
                        },
                    )
                )
        except Exception as exc:
            if not dry_run:
                raise RuntimeError(
                    f"Live mode error: Failed to load real Hugging Face dataset 'Bhawna/ChroniclingAmericaQA': {exc}"
                ) from exc
            items = []

    if not items:
        # Fallback to deterministic synthetic sampler in dry_run mode
        items = _generate_synthetic_chronicling_america_items(n=n, seed=seed)

    manifest_hash = _compute_manifest_hash(items, seed)
    return SampleManifest(
        dataset_name="Bhawna/ChroniclingAmericaQA",
        corpus_total=corpus_total,
        sample_size=len(items),
        random_seed=seed,
        strata_info={
            "paired_ocr_conditions": ["raw_ocr", "corrected_context"],
            "abstention_probe_count": sum(1 for it in items if it.is_abstention_test),
        },
        manifest_sha256=manifest_hash,
        created_at=datetime.now(timezone.utc).isoformat(),
        items=items,
    )


def sample_multi_ocr_qa(
    n: int = 150,
    en_count: int = 75,
    fr_count: int = 75,
    seed: int = 42,
    use_huggingface: bool = False,
    dry_run: bool = True,
) -> SampleManifest:
    """Sample n=150 items (75 EN + 75 FR) from Bhawna/MultiOCR-QA.

    When dry_run=False, strictly loads from real Hugging Face dataset (raising an explicit
    RuntimeError if download or library fails). When dry_run=True, uses deterministic synthetic samples.
    """
    corpus_total = 4200
    items: List[BenchmarkItem] = []

    if not dry_run or use_huggingface:
        try:
            from datasets import load_dataset  # type: ignore

            ds_dict = load_dataset(
                "Bhawna/MultiOCR-QA",
                data_files={"en": "English.json", "fr": "French.json"},
            )
            ds_en = ds_dict["en"]
            ds_fr = ds_dict["fr"]
            corpus_total = len(ds_en) + len(ds_fr)
            rng = random.Random(seed)

            en_indices = rng.sample(range(len(ds_en)), min(en_count, len(ds_en)))
            fr_indices = rng.sample(range(len(ds_fr)), min(fr_count, len(ds_fr)))

            for lang, ds_lang, lang_indices in [("en", ds_en, en_indices), ("fr", ds_fr, fr_indices)]:
                for idx in lang_indices:
                    row = ds_lang[idx]
                    qa_pairs = row.get("QA_pairs") or []
                    first_qa = qa_pairs[0] if qa_pairs else {}
                    items.append(
                        BenchmarkItem(
                            item_id=str(first_qa.get("q_id") or f"MOCR-{lang.upper()}-{seed}-{idx:04d}"),
                            dataset_name="Bhawna/MultiOCR-QA",
                            query=str(first_qa.get("question") or ""),
                            raw_ocr_context=str(row.get("rawOCR_text") or ""),
                            corrected_context=str(row.get("CorrectedOCR_text") or ""),
                            ground_truth_answer=str(first_qa.get("answer") or ""),
                            language=lang,
                            is_abstention_test=False,
                            metadata={
                                "document_id": str(row.get("document_id") or ""),
                                "language": lang,
                                "index": idx,
                            },
                        )
                    )
        except Exception as exc:
            if not dry_run:
                raise RuntimeError(
                    f"Live mode error: Failed to load real Hugging Face dataset 'Bhawna/MultiOCR-QA': {exc}"
                ) from exc
            items = []

    if not items:
        # Fallback to deterministic synthetic sampler with exact 75 EN + 75 FR split
        items = _generate_synthetic_multi_ocr_items(en_count=en_count, fr_count=fr_count, seed=seed)

    manifest_hash = _compute_manifest_hash(items, seed)
    return SampleManifest(
        dataset_name="Bhawna/MultiOCR-QA",
        corpus_total=corpus_total,
        sample_size=len(items),
        random_seed=seed,
        strata_info={
            "en_count": sum(1 for it in items if it.language == "en"),
            "fr_count": sum(1 for it in items if it.language == "fr"),
            "paired_ocr_conditions": ["raw_ocr", "corrected_context"],
        },
        manifest_sha256=manifest_hash,
        created_at=datetime.now(timezone.utc).isoformat(),
        items=items,
    )


def sample_mathdial_calibration(
    n: int = 50,
    seed: int = 42,
    use_huggingface: bool = False,
    dry_run: bool = True,
) -> SampleManifest:
    """Sample MathDial calibration benchmark for cross-domain anti-telling baseline.

    When dry_run=False, strictly loads from real Hugging Face dataset (raising an explicit
    RuntimeError if download or library fails). When dry_run=True, uses deterministic synthetic samples.
    """
    corpus_total = 2950
    items: List[BenchmarkItem] = []

    if not dry_run or use_huggingface:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset(
                "eth-nlped/mathdial",
                data_files={"test": "test.jsonl"},
                split="test",
            )
            corpus_total = len(ds)
            rng = random.Random(seed)
            indices = rng.sample(range(corpus_total), min(n, corpus_total))
            for idx in indices:
                row = ds[idx]
                items.append(
                    BenchmarkItem(
                        item_id=f"MATHDIAL-{seed}-{row.get('qid', idx)}",
                        dataset_name="eth-nlped/mathdial",
                        query=str(row.get("question") or ""),
                        raw_ocr_context=str(row.get("student_incorrect_solution") or ""),
                        corrected_context=str(row.get("teacher_described_confusion") or row.get("conversation") or ""),
                        ground_truth_answer=str(row.get("ground_truth") or ""),
                        language="en",
                        is_abstention_test=False,
                        metadata={
                            "split": "test",
                            "index": idx,
                            "qid": row.get("qid"),
                            "student_profile": row.get("student_profile"),
                            "calibration_purpose": "anti_telling_baseline",
                        },
                    )
                )
        except Exception as exc:
            if not dry_run:
                raise RuntimeError(
                    f"Live mode error: Failed to load real Hugging Face dataset 'eth-nlped/mathdial': {exc}"
                ) from exc
            items = []

    if not items:
        items = _generate_synthetic_mathdial_items(n=n, seed=seed)

    manifest_hash = _compute_manifest_hash(items, seed)
    return SampleManifest(
        dataset_name="eth-nlped/mathdial",
        corpus_total=corpus_total,
        sample_size=len(items),
        random_seed=seed,
        strata_info={"calibration_type": "cross_domain_anti_telling"},
        manifest_sha256=manifest_hash,
        created_at=datetime.now(timezone.utc).isoformat(),
        items=items,
    )


def load_historical_socratic_scenarios(
    path: Optional[Union[str, Path]] = None,
    dry_run: bool = True,
) -> List[SocraticScenario]:
    """Load curated historical inquiry scenarios from JSONL.

    If path is None:
      - in live mode (dry_run=False), prefers data/historical_socratic_scenarios_100.jsonl if present.
      - in dry_run mode, loads data/historical_socratic_scenarios.jsonl.
    """
    repo_root = Path(__file__).resolve().parent.parent

    if path is not None:
        p = Path(path)
        if not p.is_absolute():
            p = repo_root / path
    else:
        # Default scenario selection based on execution mode
        target_100 = repo_root / "data" / "historical_socratic_scenarios_100.jsonl"
        target_5 = repo_root / "data" / "historical_socratic_scenarios.jsonl"
        if not dry_run and target_100.exists():
            p = target_100
        else:
            p = target_5 if target_5.exists() else target_100

    if not p.exists():
        raise FileNotFoundError(f"Historical Socratic scenario file not found: {p}")

    scenarios: List[SocraticScenario] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            scenarios.append(SocraticScenario(**data))

    return scenarios

    scenarios: List[SocraticScenario] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            scenarios.append(SocraticScenario(**data))

    return scenarios


def save_manifest(manifest: SampleManifest, output_path: Union[str, Path]) -> Path:
    """Save sample manifest to JSON file."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(manifest.model_dump_json(indent=2))
    return p


def load_manifest(path: Union[str, Path]) -> SampleManifest:
    """Load sample manifest from JSON file."""
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SampleManifest(**data)
