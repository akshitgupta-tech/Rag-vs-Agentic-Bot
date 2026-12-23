"""Tests for LLMClient timing, DualFaissStore, RAGBot, and two-pass AgenticBot."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import faiss
import pandas as pd
import pytest

from src.agentic_bot import AgenticBot
from src.config import MOCK_ORDERS_ORIGINAL, POLICIES
from src.llm import LLMCallError, LLMClient, LLMResponse
from src.rag_bot import RAGBot
from src.vector_store import DualFaissStore, build_policy_chunks, encode_normalized
from tests.conftest import FakeEmbedder, FakeLLMClient


def test_llm_client_excludes_429_backoff_from_api_latency(monkeypatch):
    sleep_calls: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    attempts = {"n": 0}

    class RateLimitErr(Exception):
        status_code = 429

    class FakeCompletions:
        def create(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RateLimitErr("429 Rate limit reached. Please try again in 4.0s.")
            msg = SimpleNamespace(content="Hello!", tool_calls=None)
            usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = LLMClient(client=fake_sdk, max_retries=3)
    resp = client.complete("Hi", model="qwen/qwen3.8-27b")

    assert resp.content == "Hello!"
    assert resp.retries == 1
    assert sleep_calls == [5.0]
    assert resp.rate_limit_wait_seconds == pytest.approx(5.0, abs=0.01)
    assert resp.api_latency_seconds < 0.5


def test_llm_client_raises_on_exhausted_retries(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)

    class AlwaysFail:
        def create(self, **kwargs):
            raise RuntimeError("transient error")

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=AlwaysFail()))
    client = LLMClient(client=fake_sdk, max_retries=2)
    with pytest.raises(LLMCallError):
        client.complete("Hi", model="qwen/qwen3.8-27b")


def test_rag_bot_retrieves_policies_and_persists_dual_store(tmp_path: Path):
    df_train = pd.DataFrame(
        {
            "instruction": ["Where is my order?", "How do I cancel an order?", "Need a refund"],
            "response": ["Check My Orders.", "Cancel in My Orders.", "Refunds take 30 days."],
            "intent": ["track_order", "cancel_order", "get_refund"],
        }
    )
    embedder = FakeEmbedder()
    policy_chunks = build_policy_chunks(POLICIES)
    qa_docs = [f"Customer Query: {i}\nSupport Guidance: {r}" for i, r in zip(df_train["instruction"], df_train["response"])]

    qa_emb = encode_normalized(embedder, qa_docs)
    pol_emb = encode_normalized(embedder, policy_chunks)
    qa_idx = faiss.IndexFlatIP(qa_emb.shape[1])
    qa_idx.add(qa_emb)
    pol_idx = faiss.IndexFlatIP(pol_emb.shape[1])
    pol_idx.add(pol_emb)

    store = DualFaissStore(
        embedder=embedder,
        qa_index=qa_idx,
        qa_documents=qa_docs,
        qa_intents=df_train["intent"].tolist(),
        policy_index=pol_idx,
        policy_chunks=policy_chunks,
    )
    index_dir = tmp_path / "faiss_index"
    store.save(index_dir)
    reloaded = DualFaissStore.load(index_dir, embedder=embedder)

    fake_llm = FakeLLMClient([LLMResponse(content="Refund window is 30 days from purchase.", api_latency_seconds=0.12)])
    bot = RAGBot(llm_client=fake_llm, store=reloaded)

    result = bot.query("What is your refund policy?")
    assert "Company Policy -" in result["retrieved_texts"]
    assert result["llm_calls"] == 1
    assert result["latency_seconds"] >= result["llm_latency_seconds"]
    assert result["rate_limit_wait_seconds"] == 0.0


def test_agentic_bot_grounds_pass2_in_real_tool_outputs():
    pass1 = LLMResponse(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "cancel_order", "arguments": json.dumps({"order_id": "ORD002"})},
            {"id": "call_2", "name": "process_refund", "arguments": json.dumps({"order_id": "ORD002"})},
        ],
        api_latency_seconds=0.18,
    )
    pass2 = LLMResponse(
        content="Order ORD002 (Phone) has been cancelled and a refund of Rs.18,999 has been initiated.",
        api_latency_seconds=0.22,
    )
    fake_llm = FakeLLMClient([pass1, pass2])
    bot = AgenticBot(llm_client=fake_llm, random_seed=42)

    res = bot.query("Cancel order ORD002 and refund me.")
    assert res["llm_calls"] == 2
    assert res["tools_called"] == "cancel_order|process_refund"
    assert res["intent_detected"] == "multi_step"
    assert res["tool_success"] is True
    assert res["latency_seconds"] >= 0.40

    tool_role_msgs = [m for m in fake_llm.recorded_messages[1] if m.get("role") == "tool"]
    assert len(tool_role_msgs) == 2
    combined = " ".join(m["content"] for m in tool_role_msgs)
    assert "Rs.18,999" in combined and "CAN" in combined and "REF" in combined
    assert MOCK_ORDERS_ORIGINAL["ORD002"]["status"] == "processing"


def test_agentic_bot_handles_clarifying_reply_without_tool_execution():
    pass1 = LLMResponse(content="Could you share your order ID?", tool_calls=[], api_latency_seconds=0.15)
    bot = AgenticBot(llm_client=FakeLLMClient([pass1]))
    res = bot.query("Cancel my order")
    assert res["tools_called"] == ""
    assert res["tool_success"] is False
    assert res["llm_calls"] == 1
