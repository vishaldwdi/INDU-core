# I.N.D.U. — Interactive Neural Dialogue for Universities (INDU-Core)
### Generative AI for Digital Humanities: Simulating Historical Inquiry through the Agentic AI Evaluation and AIOps Harness I.N.D.U.

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://img.shields.io/badge/DOI-TBD%20upon%20v1.0.0%20release-lightgrey.svg)](https://zenodo.org/)
[![FAIR4RS Compliant](https://img.shields.io/badge/FAIR4RS-compliant-brightgreen.svg)](https://www.force11.org/fair4rs-principles)

---

## 1. Research Purpose

**I.N.D.U. (Interactive Neural Dialogue for Universities)** is an open-source evaluation and AIOps harness developed in affiliation with the **Department of History (Economic & Social History research line) at Universidade de Santiago de Compostela (USC)**. 

The harness addresses the methodological and epistemic challenges of deploying Generative AI in historical research and education:
- **Source-Bounded Archival Inquiry:** Benchmarks Retrieval-Augmented Generation (RAG) pipelines over historical primary source corpora (e.g., archival press, diplomatic papers, parliamentary debates) with strict evidentiary grounding, provenance attribution, and hallucination guardrails.
- **Socratic Cognitive Scaffolding:** Evaluates multi-turn pedagogical agent interactions against the **ICAP framework** (Interactive, Constructive, Active, Passive) and Sam Wineburg's historical thinking heuristics (sourcing, contextualization, corroboration), guiding student inquiry without preempting critical analysis.
- **OpenTelemetry & OpenInference Observability:** End-to-end tracing of retrieval passes, reasoning chains, prompt transforms, token latencies, and semantic evaluations via open observability standards.

---

## 2. Zero-Card Reproducible Stack

The harness is engineered for deterministic, reproducible execution on zero-cost academic and standard cloud infrastructure:

- **Compute & CI/CD:** GitHub Actions runners for automated testing, metadata linting, and continuous benchmarking; portable execution across Kaggle Notebooks (free T4 GPU tiers) and GitHub Codespaces.
- **Relational & State Storage:** Neon Serverless PostgreSQL for transactional state, experiment registries, and evaluation scoring runs.
- **Vector Retrieval:** Dual-mode vector indexing supporting Qdrant Cloud (managed tier) paired with a local, deterministic on-disk Qdrant mirror for offline zero-cost execution.
- **AIOps & Tracing:** Langfuse Cloud / local Arize Phoenix OSS collector, ingesting vendor-neutral OpenTelemetry / OpenInference traces for span-level inspection.
- **Model Routing & Privacy Cascade:** NVIDIA NIM and Mistral AI opt-out API cascade for clean-room evaluation, with strict enforcement **never to dispatch calls to `api.deepseek.com`** or non-compliant endpoints.

---

## 3. Third-Party Licensing Notice

This repository strictly segregates project-authored code from external dependencies, runtime orchestration components, model weights, and benchmark datasets:

- **Project-Authored Code:** All original evaluation code, schemas, and test harnesses authored in this repository are released under the [Apache License, Version 2.0](LICENSE).
- **n8n:** Referenced as an optional low-code orchestration engine. Distributed as **source-available fair-code under the Sustainable Use License (not OSI open-source)**.
- **Marker:** Used for archival document and PDF conversion pipelines. Marker code is licensed under GPL-3.0, while associated model weights are subject to modified Open Rail-M model weights licenses and terms from their respective upstream authors.
- **OpenInference:** Instrumentation standards and semantic convention libraries are licensed under **Apache-2.0**.
- **Arize Phoenix:** Observability visualization and evaluation platform licensed under the **Elastic License 2.0 (ELv2)**.

All runtime dependencies, model weights, and external datasets remain governed exclusively by their respective upstream licenses.

---

## 4. Repository Structure

```text
INDU-core/
├── .devcontainer/              # Codespaces / devcontainer definition (Python 3.11 + Docker)
├── .github/
│   └── workflows/
│       ├── ci-validate.yml     # Automated metadata, CFF validation, and test suite
│       └── keepalive.yml       # Scheduled keep-alive ping for serverless backends
├── docs/
│   └── EVALUATION_PROTOCOL.md  # Standardized evaluation protocol specification
├── indu_eval/                  # Core evaluation harness package
│   ├── __init__.py             # Package declaration (__version__ = "0.1.0")
│   ├── cascade.py              # Rate-limit-aware multi-provider inference cascade
│   ├── config.py               # Safe environment configuration and URL validation
│   ├── provenance.py           # Paginated chunk parser and archival data model
│   └── telemetry.py            # Privacy-by-default OpenTelemetry / OpenInference helper
├── tests/                      # Automated test suite
│   ├── test_core_modules.py    # Unit tests for core harness modules
│   └── test_smoke.py           # Smoke, metadata, and IP firewall verification
├── .gitignore                  # Git ignore rules for Python, caches, and local stores
├── .zenodo.json                # Synchronized Zenodo release metadata
├── CITATION.cff                # FAIR4RS citation metadata (CFF 1.2.0)
├── codemeta.json               # CodeMeta 2.0 linked metadata
├── LICENSE                     # Apache-2.0 License
├── pyproject.toml              # Build system, dependencies, and pytest configuration
└── README.md                   # Repository documentation
```

---

## 5. Citation Instructions

If you utilize the I.N.D.U. evaluation harness or methodology in your academic work, please cite it using the metadata provided in `CITATION.cff`:

```bibtex
@software{Dwivedi_INDU_2026,
  author       = {Dwivedi, Vishal},
  title        = {{I.N.D.U.: An OpenTelemetry-Instrumented RAG and Socratic Cognitive Scaffolding Evaluation Harness for Digital History}},
  version      = {0.1.0},
  year         = {2026},
  month        = nov,
  publisher    = {Zenodo},
  doi          = {TBD upon v1.0.0 release},
  url          = {https://github.com/vishaldwdi/INDU-core}
}
```
