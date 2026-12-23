"""RAGAS comparison visualizations with consistent scales and standard-error bars."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PLOTS_DIR

matplotlib.use("Agg")

RAG_COLOR = "#2563EB"
AGENTIC_COLOR = "#EA580C"


def _se(sd: float, n: int) -> float:
    if n <= 1 or np.isnan(sd):
        return 0.0
    return float(sd / math.sqrt(n))


def plot_performance_comparison(metrics: dict[str, Any], output_path: Path) -> Path:
    """Plot 1: Core RAGAS metrics (0-1 scale) with ±1 SE error bars."""
    fig, ax = plt.subplots(figsize=(11.5, 5.8))

    n_q = int(metrics.get("n_queries", 1))
    n_ms = int(metrics.get("n_multi_step", 1))

    categories = [
        f"RAGAS\nFaithfulness\n(N={n_q})",
        f"RAGAS Answer\nRelevancy\n(N={n_q})",
        f"RAGAS Answer\nCorrectness\n(N={n_q})",
        f"Multi-step\nRAGAS Score\n(N={n_ms})",
    ]
    rag_vals = [
        metrics["rag_faithfulness"],
        metrics["rag_answer_relevancy"],
        metrics["rag_answer_correctness"],
        metrics["rag_multistep_ragas"],
    ]
    agt_vals = [
        metrics["agentic_faithfulness"],
        metrics["agentic_answer_relevancy"],
        metrics["agentic_answer_correctness"],
        metrics["agentic_multistep_ragas"],
    ]
    rag_errs = [
        _se(metrics["rag_faithfulness_sd"], n_q),
        _se(metrics["rag_answer_relevancy_sd"], n_q),
        _se(metrics["rag_answer_correctness_sd"], n_q),
        _se(metrics["rag_multistep_ragas_sd"], n_ms),
    ]
    agt_errs = [
        _se(metrics["agentic_faithfulness_sd"], n_q),
        _se(metrics["agentic_answer_relevancy_sd"], n_q),
        _se(metrics["agentic_answer_correctness_sd"], n_q),
        _se(metrics["agentic_multistep_ragas_sd"], n_ms),
    ]

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        rag_vals,
        width,
        yerr=rag_errs,
        capsize=4,
        error_kw={"ecolor": "#1E3A8A", "elinewidth": 1.2, "alpha": 0.75},
        label="RAG Bot",
        color=RAG_COLOR,
        alpha=0.88,
    )
    bars2 = ax.bar(
        x + width / 2,
        agt_vals,
        width,
        yerr=agt_errs,
        capsize=4,
        error_kw={"ecolor": "#9A3412", "elinewidth": 1.2, "alpha": 0.75},
        label="Agentic Bot",
        color=AGENTIC_COLOR,
        alpha=0.88,
    )

    for bar, err in zip(bars1, rag_errs):
        h = bar.get_height()
        if not np.isnan(h):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + err + 0.02,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
            )
    for bar, err in zip(bars2, agt_errs):
        h = bar.get_height()
        if not np.isnan(h):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + err + 0.02,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
            )

    ax.set_ylabel("RAGAS Score (0–1 Scale)", fontsize=12)
    ax.set_title(
        "Plot 1: Core RAGAS Quality Comparison — RAG vs Agentic Bot\n"
        f"(Continuous 0–1 scores with ±1 SE; evaluator: {metrics['judge_model']})",
        fontsize=12,
        fontweight="bold",
        pad=26,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(
        fontsize=10.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_unsupported_claim_rate(metrics: dict[str, Any], output_path: Path) -> Path:
    """Plot 2: Claim-level Unsupported Rate (1 - RAGAS Faithfulness, %)."""
    fig, ax = plt.subplots(figsize=(7.8, 5))

    n_q = int(metrics.get("n_queries", 1))
    bots = ["RAG Bot", "Agentic Bot"]
    values = [metrics["rag_unsupported_rate"], metrics["agentic_unsupported_rate"]]
    errs = [
        _se(metrics["rag_faithfulness_sd"] * 100.0, n_q),
        _se(metrics["agentic_faithfulness_sd"] * 100.0, n_q),
    ]
    colors = [RAG_COLOR, AGENTIC_COLOR]

    bars = ax.bar(
        bots,
        values,
        yerr=errs,
        capsize=5,
        error_kw={"ecolor": "#333333", "elinewidth": 1.3, "alpha": 0.75},
        color=colors,
        alpha=0.88,
        width=0.42,
    )
    for bar, val, err in zip(bars, values, errs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + err + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
        )

    ax.set_ylabel("Unsupported Claim Rate (%)", fontsize=12)
    ax.set_title(
        "Plot 2: RAGAS Unsupported Claim Rate (1 − Faithfulness, Lower is Better)\n"
        "Atomic claims vs retrieved Q&A + Policies (RAG) | Policies + Tool Outputs (Agentic)",
        fontsize=10.8,
        fontweight="bold",
    )
    ymax = max(max(v + e for v, e in zip(values, errs)) * 1.4 + 5.0, 20.0)
    ax.set_ylim(0, min(105.0, ymax))
    ax.grid(axis="y", alpha=0.3)
    ax.annotate(
        "Lower is better (±1 SE across queries)",
        xy=(0.5, 0.92),
        xycoords="axes fraction",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_latency_comparison(
    df_rag: pd.DataFrame,
    df_agentic: pd.DataFrame,
    metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot 3: Unthrottled per-query latency time series and component breakdown."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    ax1.plot(
        df_rag["id"],
        df_rag["latency_seconds"],
        color=RAG_COLOR,
        linewidth=1.4,
        alpha=0.85,
        label=f"RAG (mean {metrics['rag_latency_mean']:.2f}s, med {metrics['rag_latency_median']:.2f}s)",
    )
    ax1.plot(
        df_agentic["id"],
        df_agentic["latency_seconds"],
        color=AGENTIC_COLOR,
        linewidth=1.4,
        alpha=0.85,
        label=(
            f"Agentic (mean {metrics['agentic_latency_mean']:.2f}s, "
            f"med {metrics['agentic_latency_median']:.2f}s)"
        ),
    )
    ax1.axhline(metrics["rag_latency_mean"], color=RAG_COLOR, linestyle="--", alpha=0.5, linewidth=1)
    ax1.axhline(metrics["agentic_latency_mean"], color=AGENTIC_COLOR, linestyle="--", alpha=0.5, linewidth=1)

    ax1.set_xlabel("Query ID", fontsize=11.5)
    ax1.set_ylabel("Unthrottled Latency (seconds)", fontsize=11.5)
    ax1.set_title("Per-Query Latency (429 Backoff Excluded)", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9.5, loc="upper right")
    ax1.grid(alpha=0.3)

    labels = ["RAG Bot\n(1 LLM call)", f"Agentic Bot\n({metrics['agentic_avg_llm_calls']:.2f} LLM calls)"]
    local_s = [metrics["rag_retrieval_latency_mean"], metrics["agentic_tool_latency_mean"]]
    llm_s = [metrics["rag_llm_latency_mean"], metrics["agentic_llm_latency_mean"]]

    ax2.bar(labels, local_s, width=0.45, color="#10B981", label="Local FAISS / Tool exec")
    ax2.bar(labels, llm_s, width=0.45, bottom=local_s, color="#6366F1", alpha=0.85, label="LLM API time")

    for i, (loc, llm) in enumerate(zip(local_s, llm_s)):
        total = loc + llm
        ax2.text(i, total + 0.03 * max(total, 0.5), f"{total:.2f}s", ha="center", va="bottom", fontweight="bold")

    ax2.set_ylabel("Mean Latency (seconds)", fontsize=11.5)
    ax2.set_title("Mean Latency Breakdown", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, max(local_s[0] + llm_s[0], local_s[1] + llm_s[1]) * 1.3 + 0.1)
    ax2.legend(fontsize=9, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Plot 3: Unthrottled Latency Comparison — RAG vs Agentic Bot", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_ragas_by_intent(df_ragas: pd.DataFrame, output_path: Path) -> Path:
    """Plot 4: Per-intent RAGAS composite score comparing RAG vs Agentic across intents + multi-step."""
    ss_df = df_ragas[~df_ragas["is_multi_step"].astype(bool)]
    ms_df = df_ragas[df_ragas["is_multi_step"].astype(bool)]

    grouped = ss_df.groupby("intent")[["rag_ragas_score", "agentic_ragas_score"]].mean()
    labels = [str(k).replace("_", "\n") for k in grouped.index]
    rag_vals = grouped["rag_ragas_score"].tolist()
    agt_vals = grouped["agentic_ragas_score"].tolist()

    if len(ms_df) > 0:
        labels.append("multi-step\n(2 actions)")
        rag_vals.append(float(ms_df["rag_ragas_score"].mean()))
        agt_vals.append(float(ms_df["agentic_ragas_score"].mean()))

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    x = np.arange(len(labels))
    width = 0.36

    bars1 = ax.bar(x - width / 2, rag_vals, width, label="RAG Bot", color=RAG_COLOR, alpha=0.88)
    bars2 = ax.bar(x + width / 2, agt_vals, width, label="Agentic Bot", color=AGENTIC_COLOR, alpha=0.88)

    for bar in (*bars1, *bars2):
        h = bar.get_height()
        if not np.isnan(h):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("Mean RAGAS Composite Score (0–1)", fontsize=12)
    ax.set_title(
        "Plot 4: Per-Intent RAGAS Composite Score (Faithfulness + Relevancy + Correctness)",
        fontsize=12.2,
        fontweight="bold",
        pad=26,
    )
    ax.set_ylim(0, 1.12)
    ax.legend(
        fontsize=10.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_nlg_metrics(metrics: dict[str, Any], output_path: Path) -> Path:
    """Plot 5: Side-by-side subplots separating BLEU (0-100) from ROUGE & Semantic Similarity (0-1)."""
    fig, (ax_bleu, ax_sim) = plt.subplots(
        1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1.0, 1.8]}
    )

    bleu_vals = [metrics["rag_bleu"], metrics["agentic_bleu"]]
    bars_b = ax_bleu.bar(
        ["RAG Bot", "Agentic Bot"],
        bleu_vals,
        color=[RAG_COLOR, AGENTIC_COLOR],
        width=0.45,
        alpha=0.88,
    )
    for bar, val in zip(bars_b, bleu_vals):
        ax_bleu.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(bleu_vals) * 0.03 + 0.2,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax_bleu.set_ylabel("BLEU Score (0–100 Scale)", fontsize=11.5)
    ax_bleu.set_title("BLEU (0–100)", fontsize=12, fontweight="bold")
    ax_bleu.set_ylim(0, max(max(bleu_vals) * 1.25 + 1.0, 10.0))
    ax_bleu.grid(axis="y", alpha=0.3)

    sim_labels = ["ROUGE-1", "ROUGE-L", "RAGAS Semantic\nSimilarity"]
    rag_r = [metrics["rag_rouge1"], metrics["rag_rougeL"], metrics["rag_semantic_similarity"]]
    agt_r = [metrics["agentic_rouge1"], metrics["agentic_rougeL"], metrics["agentic_semantic_similarity"]]
    x = np.arange(len(sim_labels))
    width = 0.34

    bars_r1 = ax_sim.bar(x - width / 2, rag_r, width, label="RAG Bot", color=RAG_COLOR, alpha=0.88)
    bars_r2 = ax_sim.bar(x + width / 2, agt_r, width, label="Agentic Bot", color=AGENTIC_COLOR, alpha=0.88)
    for bar in (*bars_r1, *bars_r2):
        h = bar.get_height()
        ax_sim.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.015,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )

    ax_sim.set_xticks(x)
    ax_sim.set_xticklabels(sim_labels, fontsize=10.5)
    ax_sim.set_ylabel("Score (0–1 Scale)", fontsize=11.5)
    ax_sim.set_title("ROUGE & RAGAS Semantic Similarity (0–1)", fontsize=12, fontweight="bold")
    ax_sim.set_ylim(0, min(1.08, max(max(rag_r + agt_r) * 1.3 + 0.05, 0.7)))
    ax_sim.legend(fontsize=10, loc="upper left")
    ax_sim.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Plot 5: Lexical & Semantic Alignment vs Reference Responses (Separate Scales)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_all_plots(
    df_rag: pd.DataFrame,
    df_agentic: pd.DataFrame,
    df_ragas: pd.DataFrame,
    metrics: dict[str, Any],
    plots_dir: Path = PLOTS_DIR,
) -> list[Path]:
    """Generate all 5 RAGAS benchmark comparison charts."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_performance_comparison(metrics, plots_dir / "plot1_performance.png"),
        plot_unsupported_claim_rate(metrics, plots_dir / "plot2_hallucination.png"),
        plot_latency_comparison(df_rag, df_agentic, metrics, plots_dir / "plot3_latency.png"),
        plot_ragas_by_intent(df_ragas, plots_dir / "plot4_ragas_by_intent.png"),
        plot_nlg_metrics(metrics, plots_dir / "plot5_nlg_metrics.png"),
    ]
