# I.N.D.U. Evaluation Protocol Specification
### Standardized Benchmark and AIOps Observability Protocol for Historical Inquiry Simulation

> **Protocol Status:** `AWAITING PROTOCOL FREEZE (v0.1.0-draft)`  
> **Academic Affiliation:** Universidade de Santiago de Compostela (USC), Department of History — Economic & Social History Research Line  
> **Repository:** [https://github.com/vishaldwdi/INDU-core](https://github.com/vishaldwdi/INDU-core)  
> **License:** Apache-2.0  

---

## 1. Protocol Overview & Objectives

This document establishes the standardized empirical evaluation protocol for **I.N.D.U. (Interactive Neural Dialogue for Universities)**. 

The evaluation framework assesses:
1. **Evidentiary Rigor & Source-Bounding:** Preventing synthetic anachronism, hallucinations, and ungrounded assertions when querying digitized primary source archives.
2. **Cognitive Scaffolding & Pedagogical Agency:** Measuring the degree to which conversational interactions stimulate student inquiry (guided historical thinking) rather than presenting unsolicited answers, evaluated against the **ICAP framework** (Interactive, Constructive, Active, Passive).
3. **Observability & Trace Auditability:** End-to-end telemetry propagation via OpenTelemetry and OpenInference standards to support rigorous scientific replayability.

---

## 2. Corpus Splits & Historical Provenance

To prevent data contamination and ensure valid out-of-sample generalization, the evaluation corpus is divided into stratified splits:

| Split Identifier | Domain / Source Corpus | Era / Coverage | Primary Document Types | Split Share |
|---|---|---|---|---|
| `CORPUS-HIST-TRAIN` | Public domain archival press & diplomatic records | Late 19th c. – Mid 20th c. | Newspaper articles, dispatches, telegrams | 60% |
| `CORPUS-HIST-VAL` | Regional socioeconomic records (Galician & Iberian trade) | Early to mid 20th c. | Port manifests, industrial records, acts | 20% |
| `CORPUS-HIST-TEST` | Frozen evaluation gold-standard query set | 19th – 20th c. curated benchmarks | Source-grounded Q&A pairs & counterfactuals | 20% |

### Source-Bounding Rules:
- All retrieval passages MUST preserve exact archival metadata (source archive identifier, series, box, page, date, repository permalink).
- Negative test cases MUST test rejection: queries seeking details outside the retrieved passages must trigger explicit provenance disclaimers rather than speculative generation.

---

## 3. Evaluation Gates & Metric Thresholds

The automated evaluation pipeline is enforced across three testing gates:

```mermaid
flowchart LR
    A["Retrieval Passages"] --> B["Gate 1: RAGAS Core"]
    B --> C["Gate 2: DeepEval Guardrails"]
    C --> D["Gate 3: Promptfoo Regressions"]
    D --> E["Passed Evaluation Run"]
```

### 3.1 Gate 1: RAGAS Automated Gates
- **Faithfulness ($\ge 0.85$):** Evaluates whether claims in the model response are strictly entailed by the retrieved context.
- **Answer Relevance ($\ge 0.80$):** Assesses whether the generated response directly addresses the user query.
- **Context Precision ($\ge 0.80$):** Measures the signal-to-noise ratio in top-$k$ retrieved chunks.
- **Context Recall ($\ge 0.80$):** Measures whether all relevant evidence required to formulate the answer was retrieved.

### 3.2 Gate 2: DeepEval Semantic & Hallucination Gates
- **Hallucination Metric ($\le 0.10$):** Strict penalty for fabricated historical entities, false dates, or unattributed citations.
- **G-Eval Historical Heuristic Alignment ($\ge 4.0 / 5.0$):** Evaluates the presence of Sam Wineburg's core heuristics:
  - *Sourcing:* Who wrote this, when, and for what purpose?
  - *Contextualization:* Situate the document in its temporal and social landscape.
  - *Corroboration:* Compare against concurrent primary accounts.

### 3.3 Gate 3: Promptfoo Deterministic Assertions
- Regex-based checks for forbidden ungrounded assertions.
- Output formatting verification (verbatim citations, markdown citation syntax).
- Latency and token expenditure budget compliance.

---

## 4. Historical-Perspective Socratic Arm

A primary objective of I.N.D.U. is evaluating **pedagogical dialogue scaffolding** without preempting student cognition:

1. **Cognitive State Classification (ICAP):**
   - **Interactive (I):** Dialogue prompts counter-questions, hypothesis generation, and evidence weighing.
   - **Constructive (C):** Learner formulates explanatory inferences grounded in sources.
   - **Active (A):** Learner identifies and selects relevant documentary evidence.
   - **Passive (P):** Learner passively receives a summarized answer (Target rate: $\le 10\%$ in Socratic mode).
2. **Socratic Guiding Heuristics:**
   - When a student asks a direct factual question about a historical event, the Socratic arm provides a guided question directing attention to a specific passage in the retrieved primary source.
   - Guard against cognitive preemption: the harness flags and penalizes instances where the agent solves the historical interpretation puzzle for the student.

---

## 5. Human-Historian Cohen's Kappa Calibration Protocol

To validate automated evaluation gates against expert domain consensus:

1. **Dual-Annotator Blind Sampling:**
   - A random sample of $N = 100$ evaluation turns is independently scored by two trained historians (postgraduate or faculty level in historical methodology).
   - Scoring criteria: Evidentiary Grounding (1–5), Historical Nuance (1–5), Socratic Restraint (1–5).
2. **Inter-Rater Reliability Threshold:**
   - **Cohen's Kappa ($\kappa$):** Target inter-rater agreement of $\kappa \ge 0.70$ (substantial agreement).
   - Calibration runs with $\kappa < 0.70$ trigger a qualitative rubric review before gating model promotion.
3. **Adjudication Procedure:**
   - Discrepancies exceeding 1 point on any 5-point scale are submitted to a third adjudicating senior historian.

---

## 6. OpenTelemetry & OpenInference Trace-ID Linkage

Every evaluation turn generates an immutable OpenTelemetry trace encompassing the entire request lifecycle:

```text
Trace Root (trace_id: 128-bit hex)
├── span: vector_db.retrieve (latency, top_k, similarity_scores)
├── span: prompt.render (template_version, system_prompt_hash)
├── span: llm.generate (model, token_counts, latency, opt_out_cascade)
└── span: evaluation.score (ragas_faithfulness, deepeval_hallucination, icap_score)
```

### Semantic Convention Requirements:
- `openinference.span.kind`: `CHAIN`, `RETRIEVER`, `LLM`, or `EVALUATOR`.
- `indu.session_id`: Deterministic run identifier linked to benchmark split.
- `indu.corpus_id`: Identifier of archival collection evaluated.
- `indu.eval.trace_link`: URI link connecting evaluation log records back to the distributed trace.

---

*This protocol remains frozen for all benchmark evaluations under INDU-core v0.1.0 release branch.*
