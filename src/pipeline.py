"""High-level benchmark pipeline stages shared by the CLI and notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.agentic_bot import AgenticBot
from src.benchmark import create_or_load_benchmark, load_and_split_bitext
from src.config import (
    AGENTIC_RESULTS_CSV,
    BENCHMARK_CSV,
    CONCLUSION_TXT,
    DEFAULT_NUM_MULTISTEP,
    DEFAULT_PER_INTENT,
    PLOTS_DIR,
    RAG_RESULTS_CSV,
    SUMMARY_CSV,
    ensure_directories,
    format_split_ratio,
)
from src.llm import LLMClient
from src.metrics import add_nlg_metrics
from src.plotting import generate_all_plots
from src.rag_bot import RAGBot
from src.ragas_eval import RagasEvaluator
from src.vector_store import DualFaissStore


def run_index_stage(
    force_rebuild_data: bool = False,
    per_intent: int = DEFAULT_PER_INTENT,
    num_multi_step: int = DEFAULT_NUM_MULTISTEP,
) -> DualFaissStore:
    """Build and cache the benchmark CSV and dual FAISS indexes without LLM calls."""
    ensure_directories()
    print(f"Loading Bitext dataset ({format_split_ratio()} stratified split)...")
    df_train, df_holdout = load_and_split_bitext()
    df_bench = create_or_load_benchmark(
        df_holdout=df_holdout,
        output_path=BENCHMARK_CSV,
        force_rebuild=force_rebuild_data,
        per_intent=per_intent,
        num_multi_step=num_multi_step,
    )
    print(f"Benchmark ready: {len(df_bench)} queries ({int(df_bench['is_multi_step'].sum())} multi-step)")
    store = DualFaissStore.build_or_load(df_train=df_train, force_rebuild=force_rebuild_data)
    print(
        f"FAISS indexes cached: {store.qa_index.ntotal:,} Q&A vectors + "
        f"{store.policy_index.ntotal} policy vectors."
    )
    return store


def run_rag_stage(
    llm_client: LLMClient,
    force_rebuild_data: bool = False,
    force_rerun: bool = False,
    per_intent: int = DEFAULT_PER_INTENT,
    num_multi_step: int = DEFAULT_NUM_MULTISTEP,
) -> pd.DataFrame:
    """Build or load FAISS indexes and run the RAG bot across the held-out benchmark."""
    ensure_directories()
    print(f"Loading Bitext dataset ({format_split_ratio()} stratified split)...")
    df_train, df_holdout = load_and_split_bitext()
    df_bench = create_or_load_benchmark(
        df_holdout=df_holdout,
        output_path=BENCHMARK_CSV,
        force_rebuild=force_rebuild_data,
        per_intent=per_intent,
        num_multi_step=num_multi_step,
    )
    print(f"Benchmark ready: {len(df_bench)} queries ({int(df_bench['is_multi_step'].sum())} multi-step)")

    rag_bot = RAGBot.from_training_data(
        df_train=df_train,
        llm_client=llm_client,
        force_rebuild=force_rebuild_data,
    )

    if force_rerun and RAG_RESULTS_CSV.exists():
        RAG_RESULTS_CSV.unlink()

    completed_ids: set[int] = set()
    rows: list[dict[str, Any]] = []
    if RAG_RESULTS_CSV.exists():
        existing = pd.read_csv(RAG_RESULTS_CSV)
        completed_ids = set(existing["id"].tolist())
        rows = existing.to_dict(orient="records")
        print(f"Resuming RAG benchmark: {len(completed_ids)}/{len(df_bench)} complete.")

    remaining = df_bench[~df_bench["id"].isin(completed_ids)]
    for _, row in tqdm(remaining.iterrows(), total=len(remaining), desc="RAG queries"):
        res = rag_bot.query(row["instruction"])
        rows.append(
            {
                "id": int(row["id"]),
                "instruction": row["instruction"],
                "ground_truth": row["ground_truth"],
                "bot_response": res["bot_response"],
                "intent": row["intent"],
                "expected_intents": row["expected_intents"],
                "expected_tools": row["expected_tools"],
                "is_multi_step": bool(row["is_multi_step"]),
                "latency_seconds": res["latency_seconds"],
                "retrieval_latency_seconds": res["retrieval_latency_seconds"],
                "llm_latency_seconds": res["llm_latency_seconds"],
                "rate_limit_wait_seconds": res["rate_limit_wait_seconds"],
                "llm_calls": res["llm_calls"],
                "retrieved_intents": res["retrieved_intents"],
                "retrieved_texts": res["retrieved_texts"],
            }
        )
        pd.DataFrame(rows).to_csv(RAG_RESULTS_CSV, index=False)

    df_rag = add_nlg_metrics(pd.DataFrame(rows).sort_values("id").reset_index(drop=True))
    df_rag.to_csv(RAG_RESULTS_CSV, index=False)
    print(
        f"Saved RAG results to {RAG_RESULTS_CSV} "
        f"(unthrottled mean latency: {df_rag['latency_seconds'].mean():.3f}s)"
    )
    return df_rag


def run_agentic_stage(
    llm_client: LLMClient,
    force_rerun: bool = False,
) -> pd.DataFrame:
    """Run the two-pass tool-calling Agentic bot across the held-out benchmark."""
    ensure_directories()
    if not BENCHMARK_CSV.exists():
        raise FileNotFoundError(f"{BENCHMARK_CSV} not found. Run the index or rag stage first.")

    df_bench = pd.read_csv(BENCHMARK_CSV)
    bot = AgenticBot(llm_client=llm_client)

    if force_rerun and AGENTIC_RESULTS_CSV.exists():
        AGENTIC_RESULTS_CSV.unlink()

    completed_ids: set[int] = set()
    rows: list[dict[str, Any]] = []
    if AGENTIC_RESULTS_CSV.exists():
        existing = pd.read_csv(AGENTIC_RESULTS_CSV)
        completed_ids = set(existing["id"].tolist())
        rows = existing.to_dict(orient="records")
        print(f"Resuming Agentic benchmark: {len(completed_ids)}/{len(df_bench)} complete.")

    remaining = df_bench[~df_bench["id"].isin(completed_ids)]
    for _, row in tqdm(remaining.iterrows(), total=len(remaining), desc="Agentic queries"):
        res = bot.query(row["instruction"])
        rows.append(
            {
                "id": int(row["id"]),
                "instruction": row["instruction"],
                "ground_truth": row["ground_truth"],
                "bot_response": res["bot_response"],
                "intent": row["intent"],
                "expected_intents": row["expected_intents"],
                "expected_tools": row["expected_tools"],
                "is_multi_step": bool(row["is_multi_step"]),
                "latency_seconds": res["latency_seconds"],
                "llm_latency_seconds": res["llm_latency_seconds"],
                "tool_latency_seconds": res["tool_latency_seconds"],
                "rate_limit_wait_seconds": res["rate_limit_wait_seconds"],
                "llm_calls": res["llm_calls"],
                "tools_called": res["tools_called"],
                "sub_intents": res["sub_intents"],
                "tool_success": bool(res["tool_success"]),
                "intent_detected": res["intent_detected"],
                "reasoning_trace": res["reasoning_trace"],
            }
        )
        pd.DataFrame(rows).to_csv(AGENTIC_RESULTS_CSV, index=False)

    df_agentic = add_nlg_metrics(pd.DataFrame(rows).sort_values("id").reset_index(drop=True))
    df_agentic.to_csv(AGENTIC_RESULTS_CSV, index=False)
    print(
        f"Saved Agentic results to {AGENTIC_RESULTS_CSV} "
        f"(unthrottled mean latency: {df_agentic['latency_seconds'].mean():.3f}s)"
    )
    return df_agentic


def run_evaluation_stage(llm_client: LLMClient) -> dict[str, Any]:
    """Evaluate both result CSVs with RAGAS, persist summary/conclusion, and render all 5 charts."""
    ensure_directories()
    df_rag = pd.read_csv(RAG_RESULTS_CSV)
    df_agentic = pd.read_csv(AGENTIC_RESULTS_CSV)

    evaluator = RagasEvaluator(llm_client=llm_client)
    report = evaluator.evaluate(df_rag, df_agentic, show_progress=True)

    report["summary_df"].to_csv(SUMMARY_CSV, index=False)
    Path(CONCLUSION_TXT).write_text(report["conclusion_text"], encoding="utf-8")
    plot_paths = generate_all_plots(
        report["df_rag"],
        report["df_agentic"],
        report["df_ragas"],
        report["metrics"],
        plots_dir=PLOTS_DIR,
    )

    print("\n" + "=" * 76)
    print("RAGAS BENCHMARK SUMMARY")
    print("=" * 76)
    print(report["summary_df"].to_string(index=False))
    print(f"\nEvaluator NaN count: {report['metrics']['judge_nan_count']}")
    print(f"Saved summary    -> {SUMMARY_CSV}")
    print(f"Saved conclusion -> {CONCLUSION_TXT}")
    print(f"Generated {len(plot_paths)} plots in {PLOTS_DIR}")
    return report
