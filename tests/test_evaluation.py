"""Tests for benchmark construction, RAGAS metrics, RagasEvaluator, and plotting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.benchmark import build_benchmark_dataframe, clean_placeholders
from src.config import TARGET_INTENTS
from src.llm import LLMResponse
from src.metrics import (
    compute_answer_correctness,
    compute_context_precision,
    compute_factual_f1,
    compute_ragas_composite,
    compute_tool_correct_exact,
    compute_tool_f1,
    normalize_for_nlg,
)
from src.plotting import generate_all_plots
from src.ragas_eval import RagasEvaluator, compute_input_fingerprint
from tests.conftest import FakeEmbedder, FakeLLMClient


def test_benchmark_builder_sanitizes_placeholders_and_multi_step_labels():
    assert "{{" not in clean_placeholders(
        "Track order {{Order Number}} for {{Currency Symbol}}{{Refund Amount}}", "ORD002"
    )

    rows = [
        {
            "instruction": f"Help with {intent} for {{{{Order Number}}}} #{i}",
            "response": f"Visit {{{{Website URL}}}} or call {{{{Customer Support Phone Number}}}} for {{{{Order Number}}}}.",
            "intent": intent,
            "category": "TEST",
        }
        for intent in TARGET_INTENTS
        for i in range(5)
    ]
    df_bench = build_benchmark_dataframe(pd.DataFrame(rows), per_intent=3, num_multi_step=6, random_seed=42)

    assert len(df_bench) == len(TARGET_INTENTS) * 3
    assert df_bench["is_multi_step"].sum() == 6
    assert not df_bench["instruction"].str.contains(r"\{\{").any()
    assert not df_bench["ground_truth"].str.contains(r"\{\{").any()

    for _, row in df_bench[df_bench["is_multi_step"]].iterrows():
        intents = row["expected_intents"].split("|")
        tools = row["expected_tools"].split("|")
        assert len(intents) == 2 and intents[0] != intents[1]
        assert len(tools) == 2 and tools[0] != tools[1]


def test_ragas_formula_helpers():
    assert compute_context_precision([True, True, True]) == pytest.approx(1.0)
    assert compute_context_precision([False, True, False]) == pytest.approx(0.5)
    assert compute_context_precision([False, False, False]) == 0.0

    f1 = compute_factual_f1(tp=3, fp=1, fn=2)
    assert f1 == pytest.approx(6 / 9)
    assert compute_answer_correctness(f1, 0.8) == pytest.approx(0.75 * (6 / 9) + 0.25 * 0.8)
    assert compute_ragas_composite(0.8, 0.6, 0.7) == pytest.approx(0.7)


def test_tool_f1_and_exact_set_matching():
    partial = {
        "intent": "track_order",
        "expected_tools": "check_order_status|escalate_to_human",
        "tools_called": "check_order_status",
    }
    complete = {
        "intent": "track_order",
        "expected_tools": "check_order_status|escalate_to_human",
        "tools_called": "escalate_to_human|check_order_status",
    }
    assert compute_tool_f1(partial) == pytest.approx(2 / 3, abs=1e-3)
    assert compute_tool_correct_exact(partial) == 0
    assert compute_tool_f1(complete) == 1.0
    assert compute_tool_correct_exact(complete) == 1


def test_normalize_for_nlg_strips_dynamic_entities():
    norm = normalize_for_nlg("Refund of Rs.18,999 for ORD002 (USR001) initiated. Ref: REF12345.")
    assert all(tok in norm for tok in ("AMOUNT", "ORDER_ID", "USER_ID", "TICKET_ID"))


def test_ragas_evaluator_preserves_full_context_and_renders_all_plots(tmp_path: Path):
    long_tail = "A" * 1800 + " TAIL_POLICY_DETAIL"
    df_rag = pd.DataFrame(
        [
            {
                "id": 1,
                "instruction": "Check order ORD001",
                "ground_truth": "Check order ORD001 in My Orders.",
                "bot_response": "You can check order ORD001 in My Orders.",
                "intent": "track_order",
                "expected_intents": "track_order",
                "expected_tools": "check_order_status",
                "is_multi_step": False,
                "latency_seconds": 0.30,
                "retrieval_latency_seconds": 0.02,
                "llm_latency_seconds": 0.28,
                "retrieved_intents": "track_order|track_order|track_order",
                "retrieved_texts": long_tail,
            },
            {
                "id": 2,
                "instruction": "Cancel ORD002 and refund it.",
                "ground_truth": "Cancel order ORD002.",
                "bot_response": "Cancel in My Orders; refunds are within 30 days.",
                "intent": "cancel_order",
                "expected_intents": "cancel_order|get_refund",
                "expected_tools": "cancel_order|process_refund",
                "is_multi_step": True,
                "latency_seconds": 0.35,
                "retrieval_latency_seconds": 0.02,
                "llm_latency_seconds": 0.33,
                "retrieved_intents": "track_order|cancel_order|track_order",
                "retrieved_texts": "Company Policy - Refund Window: 30 days from purchase.",
            },
        ]
    )
    df_agt = pd.DataFrame(
        [
            {
                "id": 1,
                "instruction": "Check order ORD001",
                "ground_truth": "Check order ORD001 in My Orders.",
                "bot_response": "Order ORD001 (Laptop) is shipped, expected in 2 days.",
                "intent": "track_order",
                "expected_intents": "track_order",
                "expected_tools": "check_order_status",
                "is_multi_step": False,
                "latency_seconds": 0.55,
                "tool_latency_seconds": 0.001,
                "llm_latency_seconds": 0.549,
                "llm_calls": 2,
                "tools_called": "check_order_status",
                "reasoning_trace": json.dumps(
                    {"tool_outputs": ["Order ORD001 (Laptop) is currently 'shipped', expected in 2 days."]}
                ),
            },
            {
                "id": 2,
                "instruction": "Cancel ORD002 and refund it.",
                "ground_truth": "Cancel order ORD002.",
                "bot_response": "Order ORD002 cancelled (CAN11111) and Rs.18,999 refund initiated (REF22222).",
                "intent": "cancel_order",
                "expected_intents": "cancel_order|get_refund",
                "expected_tools": "cancel_order|process_refund",
                "is_multi_step": True,
                "latency_seconds": 0.62,
                "tool_latency_seconds": 0.002,
                "llm_latency_seconds": 0.618,
                "llm_calls": 2,
                "tools_called": "cancel_order|process_refund",
                "reasoning_trace": json.dumps(
                    {
                        "tool_outputs": [
                            "Order ORD002 cancelled. Reference: CAN11111.",
                            "Refund of Rs.18,999 initiated for order ORD002. Reference: REF22222.",
                        ]
                    }
                ),
            },
        ]
    )

    fp1 = compute_input_fingerprint(df_rag, df_agt, "judge-a")
    df_rag_mod = df_rag.copy()
    df_rag_mod.loc[0, "bot_response"] = "Modified"
    assert fp1 != compute_input_fingerprint(df_rag_mod, df_agt, "judge-a")

    scripted = [
        LLMResponse(json.dumps({"claims_supported": 3, "claims_total": 4, "generated_questions": ["Check order ORD001?"], "factual_overlap": {"tp": 2, "fp": 1, "fn": 1}})),
        LLMResponse(json.dumps({"claims_supported": 4, "claims_total": 5, "generated_questions": ["Status of order ORD001?"], "factual_overlap": {"tp": 3, "fp": 1, "fn": 0}})),
        LLMResponse(json.dumps({"claims_supported": 2, "claims_total": 4, "generated_questions": ["Cancel ORD002?"], "factual_overlap": {"tp": 1, "fp": 2, "fn": 1}})),
        LLMResponse(json.dumps({"claims_supported": 4, "claims_total": 4, "generated_questions": ["Cancel and refund ORD002?"], "factual_overlap": {"tp": 3, "fp": 1, "fn": 0}})),
    ]
    fake_llm = FakeLLMClient(scripted)
    evaluator = RagasEvaluator(llm_client=fake_llm, embedder=FakeEmbedder(), cache_dir=tmp_path / "cache")
    report = evaluator.evaluate(df_rag, df_agt, show_progress=False)

    assert "TAIL_POLICY_DETAIL" in fake_llm.recorded_messages[0][1]["content"]
    assert report["metrics"]["judge_nan_count"] == 0
    assert report["metrics"]["rag_faithfulness"] == pytest.approx(0.625)
    assert report["metrics"]["agentic_faithfulness"] == pytest.approx(0.90)
    assert report["metrics"]["rag_context_precision"] == pytest.approx(0.75)

    plots = generate_all_plots(
        report["df_rag"],
        report["df_agentic"],
        report["df_ragas"],
        report["metrics"],
        plots_dir=tmp_path / "plots",
    )
    assert len(plots) == 5
    for p in plots:
        assert p.exists() and p.stat().st_size > 10_000
