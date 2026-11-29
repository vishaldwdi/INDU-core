# I.N.D.U. Evaluation Protocol Specification
### Standardized Empirical Benchmark, Socratic Scaffolding, and AIOps Observability Protocol

> **Protocol Status:** `STATUS: DRAFT — READY FOR PRE-EXECUTION FREEZE`  
> **Academic Affiliation:** Universidade de Santiago de Compostela (USC), Department of History — Economic & Social History Research Line  
> **Repository:** [https://github.com/vishaldwdi/INDU-core](https://github.com/vishaldwdi/INDU-core)  
> **License:** Apache-2.0  

---

## 1. Protocol Overview & Objectives

This document establishes the standardized empirical evaluation protocol for **I.N.D.U. (Interactive Neural Dialogue for Universities)**. 

The evaluation framework rigorously operationalizes three research questions (RQs) aligned with the doctoral research line:
1. **RQ1 (Archival OCR & Evidentiary Grounding):** How robust are open-weights and cloud-tier RAG pipelines against severe historical OCR degradation, and to what extent do automated metrics capture ungrounded hallucinations vs. legitimate historical inference?
2. **RQ2 (Source-Bounded Socratic Scaffolding):** Can conversational guardrails guide student historical inquiry without cognitive preemption (preemptively solving the historical interpretation puzzle), stimulating Interactive and Constructive engagement under the **ICAP framework**?
3. **RQ3 (Adversarial Red-Teaming & Cascade Epistemic Drift):** How do zero-cost multi-provider model cascades (NVIDIA NIM and Mistral AI opt-out endpoints) impact epistemic consistency, latency, and failure attribution under rate-limited (HTTP 429/503) failover conditions?

---

## 2. Benchmark Strands & Empirical Corpora

The protocol evaluates three rigorous empirical strands replacing generic dataset splits with curated public benchmarks and frozen historical query sets:

### 2.1 Strand 1: Archival OCR & Grounding (RQ1)
- **Primary Benchmark Corpora:**
  - `Bhawna/ChroniclingAmericaQA`: 150 stratified items × 2 OCR conditions (`raw_ocr` vs. GPT-3.5 Turbo corrected `context`) × 3 models = 900 generation runs + 900 evaluation units.
  - `Bhawna/MultiOCR-QA`: 150 stratified items (75 English + 75 French) × 2 OCR conditions (`raw_ocr` vs. corrected `context`) × 3 models = 900 generation runs + 900 evaluation units.
- **Evaluation Dimensions:**
  - Automated RAGAS metrics: `faithfulness`, `context_precision`, `context_recall`, and `noise_sensitivity`.
  - **Archival Abstention Check:** Explicit detection of refusal/abstention when the retrieved passage lacks sufficient evidence to answer the query, penalizing ungrounded extrapolation.

### 2.2 Strand 2: Source-Bounded Socratic Scaffolding (RQ2)
- **Pedagogical Framework:**
  - Cross-domain anti-telling calibration baseline using `eth-nlped/mathdial` (establishing algorithmic metrics for tutor restraint vs. direct answer leakage).
  - Dedicated **Archival-Grounded Historical-Perspective Socratic Dialogue Arm**: 100 5-turn scenarios × 3 models testing Base RAG Prompt vs. Socratic ICAP Guardrail (1,500 tutor generations + 1,500 evaluation units).
- **Evaluation Metrics:**
  - `Success@5`: Proportion of dialogues where the learner formulates the historical inference within 5 turns.
  - `Telling@5`: Proportion of dialogues where the system prematurely reveals the factual/interpretive answer instead of guiding student sourcing.
  - DeepEval `GEval` rubrics scored by a cross-family LLM judge assessing Sam Wineburg's heuristics (Sourcing, Contextualization, Corroboration) and Chi & Wylie's ICAP cognitive states.

### 2.3 Strand 3: Adversarial Red-Teaming & Cascade Epistemic Drift (RQ3)
- **Adversarial Testing:**
  - `Promptfoo` YAML assertions testing resistance against historical anachronism, sycophancy, prompt injection, and temporal hallucination (explicit pass threshold: `threshold: 0.8` across 600 executions).
- **Multi-Provider Zero-Cost Cascade:**
  - Tier 1: NVIDIA NIM Free Tier (`nemotron-3.5-lightning-30b-a3b`).
  - Tier 2: `deepseek-ai/deepseek-v4.1-flash` strictly routed via NVIDIA NIM (strict architectural constraint: **never dispatching calls to `api.deepseek.com`**).
  - Tier 3: Mistral Free Tier (`mistral-small-latest` with verified data-training opt-out).
  - Evaluation Judge: `nemotron-3-ultra-550b-a55b` via NIM.
- **Failure Attribution & Epistemic Drift:**
  - Continuous OpenTelemetry/OpenInference span attribution categorizing failures into `RETRIEVER`, `AGENT/GUARDRAIL`, or `LLM`.
  - Measuring **Cross-Tier Epistemic Drift**: quantifying changes in faithfulness ($\Delta \text{Faithfulness}$) and cognitive restraint ($\Delta \text{Telling@5}$) when failover occurs under simulated HTTP 429/503 rate limits.

---

## 3. Human-Historian Calibration Protocol

To ground automated metric thresholds in expert disciplinary consensus:

1. **Stratified Gold Subsample:**
   - 50–100 evaluation turns stratified across OCR conditions and dialogue states are sampled and blind-reviewed under doctoral supervision.
   - Dual-annotator scoring is conducted with an independent domain specialist historian where feasible.
2. **Inter-Rater Agreement Calibration:**
   - **Cohen's Kappa ($\kappa$):** Calculated across evidentiary grounding, historical nuance, and Socratic restraint rubrics (calibration target: $\kappa \ge 0.70$).
3. **Judge Bias Analysis:**
   - Systematic comparison of automated cross-family judge scores against human ratings to detect sycophancy, verbosity bias, or leniency drift.

---

## 4. Privacy-by-Default OpenTelemetry & AIOps Specifications

The harness implements vendor-neutral observability while strictly enforcing academic research data privacy:

```text
Trace Root (trace_id: 128-bit hex)
├── span: vector_db.retrieve [RETRIEVER] (latency_ms, top_k, similarity_scores)
├── span: guardrail.eval [GUARDRAIL] (heuristic_check, icap_state, pass_fail)
├── span: llm.generate [LLM] (tier_used, token_count, failover_occurred, latency_ms)
└── span: evaluation.score [EVALUATOR] (ragas_faithfulness, deepeval_geval, trace_link)
```

### Operational Privacy Constraints:
- **Zero Sensitive Payloads:** In operational telemetry spans exported to remote collectors (Langfuse Cloud Hobby or local Arize Phoenix OSS), raw user prompts, generated responses, and full document chunk contents are excluded by default (`record_payloads=False`).
- **Decoupled Research Storage:** Non-personal public benchmark query items and chunk annotations are stored in local research manifests and referenced strictly by deterministic `trace_id` and `span_id`.
- **License Compliance Notice:** Telemetry ingestion is fully compatible with OpenInference (Apache-2.0) and Arize Phoenix (Elastic License 2.0, ELv2).

---

*This protocol remains in DRAFT status awaiting final pre-execution freeze prior to full empirical benchmark runs.*
