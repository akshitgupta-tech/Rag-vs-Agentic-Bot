# RAG vs Agentic AI: Customer Support Bot Benchmark

> A controlled comparative study of two AI architectures for automated customer support — a **RAG bot** (dual FAISS Q&A + Policies retrieval) and a **two-pass Tool-Calling Agentic bot** (plan → execute backend tools → grounded synthesis) — evaluated with **RAGAS** continuous metrics on a 30-query held-out benchmark (5 per intent across 6 intents, including 6 multi-step queries; configurable via `--per-intent`).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Notebooks & CLI](#notebooks--cli)
- [Evaluation Metrics (RAGAS)](#evaluation-metrics-ragas)
- [Setup & Usage](#setup--usage)
- [Results](#results)
- [Key Design Choices](#key-design-choices)
- [Conclusion](#conclusion)
- [Project Structure](#project-structure)
- [References](#references)

---

## Project Overview

| Dimension | RAG Bot | Agentic Bot |
|---|---|---|
| **Core pipeline** | Embed query → retrieve top-3 Bitext Q&A pairs + top-3 `POLICIES` chunks via FAISS → single LLM pass | **Pass 1:** plan & select tool(s) via native tool calling → execute Python backend tools → **Pass 2:** synthesize response from actual tool outputs |
| **Vector store** | FAISS (`IndexFlatIP`, cosine-normalized `sentence-transformers/all-MiniLM-L6-v2`, cached on disk — 20,467 Q&A + 11 policy vectors) | None |
| **Bot LLM** | Groq `qwen/qwen3.8-27b` (`temp=0.1`, `max_tokens=512`) | Groq `qwen/qwen3.8-27b` (`temp=0.1`, `max_tokens=512`) |
| **RAGAS Evaluator** | Groq `openai/gpt-oss-20b` (`temp=0.0`) + local `all-MiniLM-L6-v2` embeddings | Groq `openai/gpt-oss-20b` (`temp=0.0`) + local `all-MiniLM-L6-v2` embeddings |
| **Policy access** | Shared `POLICIES` chunks indexed in FAISS | Shared `POLICIES` in system prompt |
| **Live backend actions** | ❌ Read-only retrieval & guidance | ✅ 6 simulated backend tools + multi-step tool chaining |

---

## Architecture

```text
Shared Dataset & Benchmark (src/benchmark.py)
  HuggingFace Bitext Customer Support Dataset
         │
    80/20 stratified split (random_state=42)
    ┌────┴──────────────────────┐
  Train (80%)                Holdout (20%)
    │                           │
    │                     Placeholder sanitization +
    │                     distinct multi-step pairing
    │                           │
    ▼                           ▼
DualFaissStore (Q&A + POLICIES) results/data/benchmark_queries.csv (30 queries)
    │                           │
    ├───[query]──► RAGBot (1 LLM pass) ──► results/data/rag_results.csv
    │
    └───[query]──► AgenticBot (Pass 1: tool calls -> Execute -> Pass 2: grounded reply)
                        │
        ┌───────────────┼───────────────┬──────────────────┬─────────────────┬───────────────┐
        ▼               ▼               ▼                  ▼                 ▼               ▼
check_order_status  process_refund  cancel_order     check_payment   escalate_to_human  log_complaint
                        │
                        ▼
               results/data/agentic_results.csv

RAGAS Evaluation Suite (src/ragas_eval.py + src/metrics.py + src/plotting.py)
  rag_results.csv + agentic_results.csv
         │
  Atomic-claim Faithfulness + Reverse-Q Answer Relevancy + Answer Correctness +
  Context Precision@3 + Tool Call F1 + Unthrottled Latency + BLEU/ROUGE
         │
  5 comparison charts + results/data/benchmark_summary.csv + results/conclusion.txt
```

---

## Notebooks & CLI

Core logic lives in cohesive modules under [`src/`](src/) and can be run via [`run_benchmark.py`](run_benchmark.py) or interactively through the notebooks.

| # | File | What it does |
|---|---|---|
| 1 | [`notebooks/Notebook_1_RAG.ipynb`](notebooks/Notebook_1_RAG.ipynb) | Stratified 80/20 Bitext split, sanitized held-out benchmark, cached dual FAISS store (`Q&A + POLICIES`), RAG benchmark run, and NLG scoring |
| 2 | [`notebooks/Notebook_2_Agentic.ipynb`](notebooks/Notebook_2_Agentic.ipynb) | Two-pass tool-calling agent (tool selection → isolated backend execution → grounded synthesis), benchmark run, and NLG scoring |
| 3 | [`notebooks/Notebook_3_Evaluation.ipynb`](notebooks/Notebook_3_Evaluation.ipynb) | RAGAS evaluation suite (`Faithfulness`, `Answer Relevancy`, `Answer Correctness`, `Context Precision@3`, `Tool Call F1`), deterministic summary, and 5 comparison charts |

---

## Evaluation Metrics (RAGAS)

| Metric | Method (Es et al., 2023) | Scope & Notes |
|---|---|---|
| **RAGAS Faithfulness (0–1)** | Atomic-claim verification ratio (`supported / total`) | RAG verified against retrieved Q&A + Policies; Agentic against `POLICIES` + actual tool outputs |
| **RAGAS Unsupported Claim Rate (%)** | `(1 − Faithfulness) × 100` | Claim-level ungroundedness rate (lower is better) |
| **RAGAS Answer Relevancy (0–1)** | Mean cosine similarity of 3 reverse-engineered questions vs original query (`all-MiniLM-L6-v2`) | Continuous embedding alignment |
| **RAGAS Answer Correctness (0–1)** | `0.75 × Atomic Factual F1 + 0.25 × Semantic Similarity` | Combines factual overlap with reference semantic alignment |
| **RAGAS Semantic Similarity (0–1)** | Cosine similarity between response and reference embeddings | Deterministic embedding metric |
| **RAGAS Multi-step Quality (0–1)** | Mean `(Faithfulness + Answer Relevancy + Answer Correctness) / 3` on multi-step queries | Continuous quality comparison on 2-action requests (`N=6`) |
| **RAGAS Context Precision@3 (0–1)** | Mean Average Precision over top-3 retrieved Q&A chunks | RAG only (exact ground-truth intent match) |
| **Tool Call F1 (0–1)** | Set-level F1 between expected and invoked tools | Agentic only (`N/A` for RAG) |
| **Unthrottled Latency (s)** | `time.perf_counter()` mean & median | Excludes HTTP 429 pacing/backoff; breaks down local FAISS/tool compute vs LLM API time |
| **BLEU (0–100) & ROUGE-L (0–1)** | `sacrebleu` + `rouge-score` (single-step queries) | Symmetrically normalized IDs/amounts; measures lexical similarity to Bitext reference phrasing |

---

## Setup & Usage

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/keys)

### Local Setup (CLI or Jupyter)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export GROQ_API_KEY="your-groq-api-key"

# Build and cache the dual FAISS store once, then run RAG -> Agentic -> RAGAS Evaluation & Plots
python run_benchmark.py --step index --force-rebuild
python run_benchmark.py --step all --force-rerun
```

To run larger samples on higher rate-limit tiers, pass `--per-intent 10 --num-multistep 10` (or override models via `BOT_MODEL` and `JUDGE_MODEL`).

### Running Tests

```bash
pip install pytest
pytest -v
```

### Running on Google Colab

1. Open [`notebooks/Notebook_1_RAG.ipynb`](notebooks/Notebook_1_RAG.ipynb), [`notebooks/Notebook_2_Agentic.ipynb`](notebooks/Notebook_2_Agentic.ipynb), and [`notebooks/Notebook_3_Evaluation.ipynb`](notebooks/Notebook_3_Evaluation.ipynb) in Colab (Step 0 clones the repo and installs `requirements.txt` automatically if not already present).
2. Store your Groq API key in Colab's **Secrets** sidebar under `GROQ_API_KEY`.
3. Run Notebook 1 → Notebook 2 → Notebook 3 in order.

---

## Results

### Summary Table

Evaluated on 30 held-out queries (5 per intent × 6 intents, 6 multi-step; bot model: `qwen/qwen3.8-27b`, RAGAS evaluator: `openai/gpt-oss-20b` + `all-MiniLM-L6-v2`, `0` NaNs). Continuous metrics report `mean ± SD`:

| Metric | RAG Bot | Agentic Bot | Better |
|---|---:|---:|---|
| RAGAS Faithfulness (0–1) | 0.737 ± 0.217 | **0.808 ± 0.272** | ✅ Agentic |
| RAGAS Unsupported Claim Rate (%) | 26.3% | **19.2%** | ✅ Agentic |
| RAGAS Answer Relevancy (0–1) | **0.510 ± 0.169** | 0.368 ± 0.136 | ✅ RAG |
| RAGAS Answer Correctness (0–1) | **0.556 ± 0.262** | 0.397 ± 0.242 | ✅ RAG |
| RAGAS Semantic Similarity (0–1) | **0.747 ± 0.139** | 0.631 ± 0.140 | ✅ RAG |
| RAGAS Multi-step Quality (0–1) | 0.518 ± 0.110 | **0.599 ± 0.109** | ✅ Agentic |
| RAGAS Context Precision@3 (0–1) | **0.983 ± 0.091** | N/A (no retriever) | ✅ RAG (only) |
| Tool Call F1 (0–1) | N/A (no tool execution) | **0.533** (16/30 exact) | ✅ Agentic (only) |
| Avg Unthrottled Latency (s) | **0.743** | 0.902 | ✅ RAG |
| Median Unthrottled Latency (s) | **0.636** | 0.936 | ✅ RAG |
| BLEU Score (single-step, 0–100) | **14.80** | 5.12 | ✅ RAG |
| ROUGE-L Score (single-step, 0–1) | **0.328** | 0.193 | ✅ RAG |

---

### Plot 1 — Core RAGAS Quality Comparison

![Core RAGAS Quality Comparison](results/plots/plot1_performance.png)

RAGAS surfaces a realistic architectural trade-off: the Agentic bot leads on atomic-claim **Faithfulness (0.808 vs 0.737)** and **Multi-step RAGAS Quality (0.599 vs 0.518)**, while RAG leads on **Answer Relevancy (0.510 vs 0.368)** and reference-anchored **Answer Correctness (0.556 vs 0.397)** because RAG mirrors the single-turn Bitext reference style whereas the Agentic bot responds with concise tool confirmations or clarifying follow-up questions on under-specified queries.

---

### Plot 2 — RAGAS Unsupported Claim Rate (1 − Faithfulness)

![RAGAS Unsupported Claim Rate](results/plots/plot2_hallucination.png)

Decomposing responses into atomic claims shows **19.2%** unsupported claims for Agentic versus **26.3%** for RAG. Most unsupported claims stem from helpful conversational extrapolations (illustrative examples or generic troubleshooting advice not stated verbatim in retrieved chunks or `POLICIES`) rather than fabricated order data.

---

### Plot 3 — Unthrottled Latency Comparison & Breakdown

![Unthrottled Latency Comparison](results/plots/plot3_latency.png)

With HTTP 429 rate-limit waits excluded from timing, **RAG is faster** (**0.743s mean / 0.636s median** vs Agentic's **0.902s mean / 0.936s median**). Local FAISS retrieval over 20,467 vectors adds only **38 ms** on average while achieving **0.983 Context Precision@3**, whereas two-pass tool execution incurs an extra LLM synthesis round-trip (**1.53 LLM calls/query** average).

---

### Plot 4 — Per-Intent RAGAS Composite Score

![Per-Intent RAGAS Composite Score](results/plots/plot4_ragas_by_intent.png)

Breaking down the composite RAGAS score across intents highlights where each architecture excels: RAG scores higher on single-step informational intents aligned with Bitext support templates (`payment_issue`: **0.73 vs 0.56**, `cancel_order`: **0.63 vs 0.47**, `complaint`: **0.63 vs 0.51**), while the Agentic bot pulls ahead on live lookup and compound workloads (`track_order`: **0.51 vs 0.48**, `multi-step`: **0.60 vs 0.52**).

---

### Plot 5 — Lexical & Semantic Alignment vs Reference Responses

![Lexical & Semantic Alignment](results/plots/plot5_nlg_metrics.png)

On single-step queries evaluated against Bitext reference responses, RAG scores higher across **BLEU (14.80 vs 5.12)**, **ROUGE-1 (0.491 vs 0.311)**, **ROUGE-L (0.328 vs 0.193)**, and **RAGAS Semantic Similarity (0.747 vs 0.631)**, reflecting phrasing similarity to retrieved Bitext examples rather than live backend action execution.

---

## Key Design Choices

- **Zero data leakage:** The FAISS store is built strictly from the 80% training split; benchmark queries come exclusively from the 20% held-out split.
- **Equal policy access:** Both architectures have access to the shared `POLICIES` dictionary (indexed in `DualFaissStore` for RAG; included in system instructions for Agentic).
- **Two-pass tool grounding:** The Agentic bot executes backend tools *before* writing its customer reply, feeding real tool outputs (order status, item, refund amount, ticket ID, or error conditions) into Pass 2 and requiring explicit IDs before mutating state.
- **Controlled hyperparameters:** Both bots share the same model (`qwen/qwen3.8-27b`), `temperature=0.1`, and `max_tokens=512`.
- **Continuous RAGAS evaluation:** Atomic-claim decomposition combined with local `all-MiniLM-L6-v2` embeddings avoids coarse binary score saturation, backed by input-hash-keyed resumable caching.
- **Unthrottled timing:** `LLMClient` disables implicit SDK retries (`max_retries=0`) and tracks pacing/429 waits outside active API latency.

---

## Conclusion

- **Agentic (two-pass tool calling)** leads on **RAGAS Faithfulness (0.808 vs 0.737)**, lower **Unsupported Claim Rate (19.2% vs 26.3%)**, and **Multi-step RAGAS Quality (0.599 vs 0.518)**, while enabling live backend execution (**Tool Call F1: 0.533**, executing all queries with explicit IDs and all multi-step tool chains while safely asking clarifying questions on under-specified queries).
- **RAG (dual FAISS Q&A + Policies)** leads on **unthrottled latency (0.743s vs 0.902s; FAISS lookup 38 ms)**, **Context Precision@3 (0.983)**, **Answer Relevancy (0.510 vs 0.368)**, **Answer Correctness (0.556 vs 0.397)**, **Semantic Similarity (0.747 vs 0.631)**, and lexical NLG overlap (**BLEU 14.80 vs 5.12**; **ROUGE-L 0.328 vs 0.193**).
- In production customer support, an **Agentic tool-calling architecture** fits transactional workflows requiring live lookups and account mutations, whereas **RAG** fits low-latency informational FAQ/policy retrieval—or serves cleanly as a read-only retrieval tool inside an agentic system.

Full deterministic write-up: [`results/conclusion.txt`](results/conclusion.txt).

---

## Project Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── config.py                     # Shared policies, mock data, hyperparameters, env/Colab helpers
│   ├── llm.py                        # Groq client with unthrottled timing & token-aware pacing
│   ├── tool_schemas.py               # OpenAI/Groq JSON tool schemas
│   ├── tools.py                      # 6 isolated backend support tools + safe dispatch
│   ├── benchmark.py                  # Stratified 80/20 split, placeholder sanitization, multi-step builder
│   ├── vector_store.py               # Persisted cosine-normalized DualFaissStore (Q&A + Policies)
│   ├── rag_bot.py                    # Single-pass RAG customer-support bot
│   ├── agentic_bot.py                # Two-pass tool-calling Agentic bot (plan -> execute -> synthesize)
│   ├── metrics.py                    # RAGAS formulas, NLG scorers, tool-call F1, summary builder
│   ├── ragas_eval.py                 # Continuous RAGAS evaluator with hash-keyed resumable caching
│   ├── plotting.py                   # 5 RAGAS comparison plots with ±1 SE & separated scales
│   └── pipeline.py                   # High-level stage runners shared by CLI and notebooks
├── notebooks/
│   ├── Notebook_1_RAG.ipynb          # RAG pipeline notebook
│   ├── Notebook_2_Agentic.ipynb      # Agentic pipeline notebook
│   └── Notebook_3_Evaluation.ipynb   # RAGAS evaluation & visualization notebook
├── tests/
│   ├── conftest.py                   # Shared offline test doubles
│   ├── test_tools.py                 # Config, tool safety, and schema tests
│   ├── test_bots.py                  # LLM timing, DualFaissStore, RAGBot, and AgenticBot tests
│   ├── test_evaluation.py            # Benchmark builder, RAGAS metrics, evaluator, and plotting tests
│   └── test_notebooks.py             # Notebook JSON & Python syntax checks
├── results/
│   ├── data/
│   │   ├── benchmark_queries.csv     # 30-query held-out benchmark (configurable via --per-intent)
│   │   ├── rag_results.csv           # RAG bot outputs & unthrottled timings
│   │   ├── agentic_results.csv       # Agentic bot outputs, tool traces & unthrottled timings
│   │   └── benchmark_summary.csv     # Aggregated RAGAS & latency comparison table
│   ├── plots/
│   │   ├── plot1_performance.png
│   │   ├── plot2_hallucination.png
│   │   ├── plot3_latency.png
│   │   ├── plot4_ragas_by_intent.png
│   │   └── plot5_nlg_metrics.png
│   └── conclusion.txt
├── run_benchmark.py                  # Thin CLI entry point
├── pyproject.toml                    # Pytest configuration
├── requirements.txt
└── README.md
```

---

## References

- [Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Groq API](https://console.groq.com/docs)
- Es et al., 2023 — *RAGAS: Automated Evaluation of Retrieval Augmented Generation*
- Lewis et al., 2020 — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- Yao et al., 2023 — *ReAct: Synergizing Reasoning and Acting in Language Models*

---

## Author

**Akshit Gupta**
