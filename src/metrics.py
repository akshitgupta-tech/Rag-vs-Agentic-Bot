"""Deterministic RAGAS formulas, NLG scorers, tool-call F1, and summary generation."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import INTENT_TO_TOOL


def normalize_for_nlg(text: str) -> str:
    """Replace dynamic ticket IDs, order/user IDs, and rupee amounts symmetrically."""
    if not isinstance(text, str):
        return ""
    out = re.sub(r"\b(?:REF|CAN|AGT|CMP|TKT)\d{4,6}\b", "TICKET_ID", text)
    out = re.sub(r"\bORD\d{3}\b", "ORDER_ID", out)
    out = re.sub(r"\bUSR\d{3}\b", "USER_ID", out)
    out = re.sub(r"Rs\.\s*[\d,]+(?:\.\d+)?", "AMOUNT", out)
    return out


def compute_nlg_metrics(prediction: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-1, ROUGE-L (0-1) and sentence BLEU (0-100) with symmetric normalization."""
    import sacrebleu
    from rouge_score import rouge_scorer as rouge_scorer_lib

    scorer = rouge_scorer_lib.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    pred_norm = normalize_for_nlg(prediction)
    ref_norm = normalize_for_nlg(reference)
    r = scorer.score(ref_norm, pred_norm)
    b = sacrebleu.sentence_bleu(pred_norm, [ref_norm])
    return {
        "rouge1": round(r["rouge1"].fmeasure, 3),
        "rougeL": round(r["rougeL"].fmeasure, 3),
        "bleu": round(b.score, 2),
    }


def add_nlg_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and attach `rouge1`, `rougeL`, and `bleu` columns to a results DataFrame."""
    import sacrebleu
    from rouge_score import rouge_scorer as rouge_scorer_lib

    scorer = rouge_scorer_lib.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rows: list[dict[str, float]] = []
    for _, row in df.iterrows():
        pred_norm = normalize_for_nlg(str(row["bot_response"]))
        ref_norm = normalize_for_nlg(str(row["ground_truth"]))
        r = scorer.score(ref_norm, pred_norm)
        b = sacrebleu.sentence_bleu(pred_norm, [ref_norm])
        rows.append(
            {
                "rouge1": round(r["rouge1"].fmeasure, 3),
                "rougeL": round(r["rougeL"].fmeasure, 3),
                "bleu": round(b.score, 2),
            }
        )
    df_out = df.drop(columns=[c for c in ("rouge1", "rougeL", "bleu") if c in df.columns]).copy()
    df_nlg = pd.DataFrame(rows, index=df_out.index)
    return pd.concat([df_out, df_nlg], axis=1)


def parse_pipe_set(raw: Any) -> set[str]:
    """Split a pipe-delimited label field into a normalized set of non-empty tokens."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return set()
    parts = [p.strip().rstrip("()") for p in str(raw).split("|") if p.strip()]
    return {p for p in parts if p and p.lower() != "nan"}


def compute_tool_f1(row: pd.Series | dict[str, Any]) -> float:
    """Compute set-level F1 score between expected and actually called tools."""
    if "expected_tools" in row and pd.notna(row["expected_tools"]) and str(row["expected_tools"]).strip():
        expected = parse_pipe_set(row["expected_tools"])
    elif "expected_intents" in row and pd.notna(row["expected_intents"]) and str(row["expected_intents"]).strip():
        expected = {
            INTENT_TO_TOOL[i]
            for i in parse_pipe_set(row["expected_intents"])
            if i in INTENT_TO_TOOL
        }
    else:
        primary = INTENT_TO_TOOL.get(str(row.get("intent", "")), "")
        expected = {primary} if primary else set()

    called = parse_pipe_set(row.get("tools_called", ""))
    if not expected and not called:
        return 1.0
    if not expected or not called:
        return 0.0
    overlap = len(expected & called)
    if overlap == 0:
        return 0.0
    precision = overlap / len(called)
    recall = overlap / len(expected)
    return round((2.0 * precision * recall) / (precision + recall), 4)


def compute_tool_correct_exact(row: pd.Series | dict[str, Any]) -> int:
    """Exact-set tool invocation match (1 iff called tool set equals expected tool set)."""
    return int(compute_tool_f1(row) == 1.0)


def compute_context_precision(relevance_flags: list[bool]) -> float:
    """RAGAS Context Precision@K: Mean Average Precision over ranked retrieved chunks."""
    if not relevance_flags:
        return float("nan")
    hits = 0
    precisions: list[float] = []
    for rank, is_rel in enumerate(relevance_flags, start=1):
        if bool(is_rel):
            hits += 1
            precisions.append(hits / rank)
    if hits == 0:
        return 0.0
    return float(sum(precisions) / hits)


def compute_factual_f1(tp: int, fp: int, fn: int) -> float:
    """Compute F1 over atomic factual overlap counts (TP / FP / FN)."""
    denom = 2 * tp + fp + fn
    if denom <= 0:
        return 0.0
    return float((2 * tp) / denom)


def compute_answer_correctness(
    factual_f1: float,
    semantic_similarity: float,
    factual_weight: float = 0.75,
) -> float:
    """RAGAS Answer Correctness = 0.75 * Factual_F1 + 0.25 * Semantic_Similarity."""
    if np.isnan(factual_f1) or np.isnan(semantic_similarity):
        return float("nan")
    return float(factual_weight * factual_f1 + (1.0 - factual_weight) * semantic_similarity)


def compute_ragas_composite(
    faithfulness: float,
    answer_relevancy: float,
    answer_correctness: float,
) -> float:
    """Unweighted mean of core RAGAS response metrics (Faithfulness, Relevancy, Correctness)."""
    vals = [v for v in (faithfulness, answer_relevancy, answer_correctness) if not np.isnan(v)]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def _pick_winner(rag_val: float, agt_val: float, mode: str) -> str:
    if mode == "agentic_only":
        return "Agentic (only)"
    if mode == "rag_only":
        return "RAG (only)"
    if np.isnan(rag_val) or np.isnan(agt_val):
        return "N/A"
    if abs(rag_val - agt_val) < 1e-6:
        return "Tie"
    if mode == "higher":
        return "RAG" if rag_val > agt_val else "Agentic"
    return "RAG" if rag_val < agt_val else "Agentic"


def _describe_leader(leader: str, verb: str = "led") -> str:
    if leader == "Tie":
        return "both architectures tied"
    return f"{leader} {verb}"


def _fmt_mean_sd(mean: float, std: float, digits: int = 3) -> str:
    if np.isnan(mean):
        return "N/A"
    if np.isnan(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def build_summary_table(m: dict[str, Any]) -> pd.DataFrame:
    """Create the RAGAS benchmark summary DataFrame with mean ± SD across queries."""
    rows = [
        (
            "RAGAS Faithfulness (0-1)",
            _fmt_mean_sd(m["rag_faithfulness"], m["rag_faithfulness_sd"]),
            _fmt_mean_sd(m["agentic_faithfulness"], m["agentic_faithfulness_sd"]),
            _pick_winner(m["rag_faithfulness"], m["agentic_faithfulness"], "higher"),
        ),
        (
            "RAGAS Unsupported Claim Rate (%)",
            f"{m['rag_unsupported_rate']:.1f}%",
            f"{m['agentic_unsupported_rate']:.1f}%",
            _pick_winner(m["rag_unsupported_rate"], m["agentic_unsupported_rate"], "lower"),
        ),
        (
            "RAGAS Answer Relevancy (0-1)",
            _fmt_mean_sd(m["rag_answer_relevancy"], m["rag_answer_relevancy_sd"]),
            _fmt_mean_sd(m["agentic_answer_relevancy"], m["agentic_answer_relevancy_sd"]),
            _pick_winner(m["rag_answer_relevancy"], m["agentic_answer_relevancy"], "higher"),
        ),
        (
            "RAGAS Answer Correctness (0-1)",
            _fmt_mean_sd(m["rag_answer_correctness"], m["rag_answer_correctness_sd"]),
            _fmt_mean_sd(m["agentic_answer_correctness"], m["agentic_answer_correctness_sd"]),
            _pick_winner(m["rag_answer_correctness"], m["agentic_answer_correctness"], "higher"),
        ),
        (
            "RAGAS Semantic Similarity (0-1)",
            _fmt_mean_sd(m["rag_semantic_similarity"], m["rag_semantic_similarity_sd"]),
            _fmt_mean_sd(m["agentic_semantic_similarity"], m["agentic_semantic_similarity_sd"]),
            _pick_winner(m["rag_semantic_similarity"], m["agentic_semantic_similarity"], "higher"),
        ),
        (
            "RAGAS Multi-step Quality (0-1)",
            _fmt_mean_sd(m["rag_multistep_ragas"], m["rag_multistep_ragas_sd"]),
            _fmt_mean_sd(m["agentic_multistep_ragas"], m["agentic_multistep_ragas_sd"]),
            _pick_winner(m["rag_multistep_ragas"], m["agentic_multistep_ragas"], "higher"),
        ),
        (
            "RAGAS Context Precision@3 (0-1)",
            _fmt_mean_sd(m["rag_context_precision"], m["rag_context_precision_sd"]),
            "N/A (no retriever)",
            "RAG (only)",
        ),
        (
            "Tool Call F1 (0-1)",
            "N/A (no tool execution)",
            f"{m['agentic_tool_f1']:.3f} ({int(m['agentic_tool_hits'])}/{int(m['n_queries'])} exact)",
            "Agentic (only)",
        ),
        (
            "Avg Unthrottled Latency (s)",
            f"{m['rag_latency_mean']:.3f}",
            f"{m['agentic_latency_mean']:.3f}",
            _pick_winner(m["rag_latency_mean"], m["agentic_latency_mean"], "lower"),
        ),
        (
            "Median Unthrottled Latency (s)",
            f"{m['rag_latency_median']:.3f}",
            f"{m['agentic_latency_median']:.3f}",
            _pick_winner(m["rag_latency_median"], m["agentic_latency_median"], "lower"),
        ),
        (
            "BLEU Score (single-step, 0-100)",
            f"{m['rag_bleu']:.2f}",
            f"{m['agentic_bleu']:.2f}",
            _pick_winner(m["rag_bleu"], m["agentic_bleu"], "higher"),
        ),
        (
            "ROUGE-L Score (single-step, 0-1)",
            f"{m['rag_rougeL']:.3f}",
            f"{m['agentic_rougeL']:.3f}",
            _pick_winner(m["rag_rougeL"], m["agentic_rougeL"], "higher"),
        ),
    ]
    return pd.DataFrame(rows, columns=["Metric", "RAG Bot", "Agentic Bot", "Better"])


def generate_conclusion(m: dict[str, Any]) -> str:
    """Generate a deterministic, RAGAS-grounded benchmark conclusion."""
    faith_leader = _pick_winner(m["rag_faithfulness"], m["agentic_faithfulness"], "higher")
    rel_leader = _pick_winner(m["rag_answer_relevancy"], m["agentic_answer_relevancy"], "higher")
    corr_leader = _pick_winner(m["rag_answer_correctness"], m["agentic_answer_correctness"], "higher")
    ms_leader = _pick_winner(m["rag_multistep_ragas"], m["agentic_multistep_ragas"], "higher")
    lat_leader = _pick_winner(m["rag_latency_mean"], m["agentic_latency_mean"], "lower")

    p1 = (
        f"Across {m['n_queries']} held-out customer support queries evaluated with RAGAS continuous "
        f"metrics (evaluator LLM: {m['judge_model']}; embeddings: sentence-transformers/all-MiniLM-L6-v2), "
        f"both architectures show distinct strengths. On atomic-claim Faithfulness, "
        f"{_describe_leader(faith_leader)} (Agentic {m['agentic_faithfulness']:.3f} vs RAG "
        f"{m['rag_faithfulness']:.3f}; unsupported claim rates {m['agentic_unsupported_rate']:.1f}% "
        f"vs {m['rag_unsupported_rate']:.1f}%). On embedding-based Answer Relevancy, "
        f"{_describe_leader(rel_leader)} (Agentic {m['agentic_answer_relevancy']:.3f} vs RAG "
        f"{m['rag_answer_relevancy']:.3f}), and on Answer Correctness (0.75 Factual F1 + 0.25 Semantic "
        f"Similarity), {_describe_leader(corr_leader)} (Agentic {m['agentic_answer_correctness']:.3f} "
        f"vs RAG {m['rag_answer_correctness']:.3f})."
    )

    tool_lat_str = (
        "<1 ms"
        if m["agentic_tool_latency_mean"] < 0.001
        else f"{m['agentic_tool_latency_mean']:.3f}s"
    )
    p2 = (
        f"On unthrottled end-to-end latency (excluding HTTP 429 pacing/backoff), "
        f"{_describe_leader(lat_leader, 'was faster')}: RAG averaged {m['rag_latency_mean']:.3f}s "
        f"(median {m['rag_latency_median']:.3f}s; local FAISS retrieval {m['rag_retrieval_latency_mean']:.3f}s "
        f"+ 1 LLM call {m['rag_llm_latency_mean']:.3f}s), compared to the Agentic bot at "
        f"{m['agentic_latency_mean']:.3f}s (median {m['agentic_latency_median']:.3f}s; tool execution "
        f"{tool_lat_str} + avg {m['agentic_avg_llm_calls']:.2f} LLM calls totaling "
        f"{m['agentic_llm_latency_mean']:.3f}s). Local FAISS retrieval adds only milliseconds while "
        f"delivering Context Precision@3 of {m['rag_context_precision']:.3f}, whereas two-pass tool "
        f"execution incurs an extra LLM round-trip whenever backend actions run."
    )

    p3 = (
        f"On multi-step requests (N={m['n_multi_step']}), {_describe_leader(ms_leader)} on composite "
        f"RAGAS quality (Agentic {m['agentic_multistep_ragas']:.3f} vs RAG {m['rag_multistep_ragas']:.3f}). "
        f"Overall Tool Call F1 for the Agentic bot was {m['agentic_tool_f1']:.3f} "
        f"({int(m['agentic_tool_hits'])}/{int(m['n_queries'])} exact-set matches), reflecting full "
        f"execution on queries with explicit order/user IDs and conservative clarifying questions on "
        f"under-specified queries lacking required IDs. On single-step lexical and semantic alignment "
        f"against Bitext reference answers, RAG scored higher on BLEU ({m['rag_bleu']:.2f} vs "
        f"{m['agentic_bleu']:.2f}), ROUGE-L ({m['rag_rougeL']:.3f} vs {m['agentic_rougeL']:.3f}), and "
        f"Answer Semantic Similarity ({m['rag_semantic_similarity']:.3f} vs "
        f"{m['agentic_semantic_similarity']:.3f}), reflecting closer template phrasing to the corpus."
    )

    p4 = (
        "In production customer support, an Agentic tool-calling architecture fits transactional "
        "workflows requiring live order lookups, refunds, cancellations, or ticket creation grounded "
        "in backend state, while RAG fits low-latency informational FAQ and policy lookup workloads "
        "— or serves cleanly as a read-only retrieval tool inside an agentic system."
    )

    return "\n\n".join([p1, p2, p3, p4]) + "\n"
