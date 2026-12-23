"""Thin CLI entry point for running the RAG vs Agentic benchmark pipeline.

Usage:
    export GROQ_API_KEY="your-key"
    python run_benchmark.py --step index --force-rebuild
    python run_benchmark.py --step all --force-rerun
"""

from __future__ import annotations

import argparse

from src.config import DEFAULT_NUM_MULTISTEP, DEFAULT_PER_INTENT
from src.llm import LLMClient
from src.pipeline import (
    run_agentic_stage,
    run_evaluation_stage,
    run_index_stage,
    run_rag_stage,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG vs Agentic customer-support benchmark.")
    parser.add_argument(
        "--step",
        choices=["index", "rag", "agentic", "evaluate", "all"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--per-intent",
        type=int,
        default=DEFAULT_PER_INTENT,
        help=f"Queries sampled per intent (default: {DEFAULT_PER_INTENT}, x6 intents).",
    )
    parser.add_argument(
        "--num-multistep",
        type=int,
        default=DEFAULT_NUM_MULTISTEP,
        help=f"Synthetic multi-step queries in benchmark (default: {DEFAULT_NUM_MULTISTEP}).",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild benchmark_queries.csv and FAISS index from scratch.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Re-run queries from scratch instead of resuming existing CSVs.",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=1.0,
        help="Minimum seconds between Groq requests (proactive pacing; excluded from latency).",
    )
    parser.add_argument(
        "--tpm-budget",
        type=int,
        default=7200,
        help="Sliding 60s token budget per model (0 disables).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.step == "index":
        run_index_stage(
            force_rebuild_data=args.force_rebuild,
            per_intent=args.per_intent,
            num_multi_step=args.num_multistep,
        )
        return

    llm_client = LLMClient(
        min_request_interval=args.min_interval,
        tpm_budget=args.tpm_budget or None,
    )

    if args.step in ("rag", "all"):
        run_rag_stage(
            llm_client=llm_client,
            force_rebuild_data=args.force_rebuild,
            force_rerun=args.force_rerun,
            per_intent=args.per_intent,
            num_multi_step=args.num_multistep,
        )
    if args.step in ("agentic", "all"):
        run_agentic_stage(llm_client=llm_client, force_rerun=args.force_rerun)
    if args.step in ("evaluate", "all"):
        run_evaluation_stage(llm_client=llm_client)


if __name__ == "__main__":
    main()
