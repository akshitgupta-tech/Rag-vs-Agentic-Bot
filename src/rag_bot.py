"""RAG customer-support bot composing DualFaissStore retrieval with LLM generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    BOT_MAX_TOKENS,
    BOT_MODEL,
    BOT_TEMPERATURE,
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    FAISS_INDEX_DIR,
    TOP_K,
)
from src.llm import LLMClient
from src.vector_store import DualFaissStore


class RAGBot:
    """Single-pass Retrieval-Augmented Generation customer-support assistant."""

    def __init__(
        self,
        llm_client: LLMClient,
        store: DualFaissStore,
        model: str = BOT_MODEL,
        top_k: int = TOP_K,
        policy_top_k: int = 3,
        temperature: float = BOT_TEMPERATURE,
        max_tokens: int = BOT_MAX_TOKENS,
    ) -> None:
        self.llm = llm_client
        self.store = store
        self.model = model
        self.top_k = top_k
        self.policy_top_k = policy_top_k
        self.temperature = temperature
        self.max_tokens = max_tokens

    @classmethod
    def from_training_data(
        cls,
        df_train: pd.DataFrame,
        llm_client: LLMClient,
        embed_model_name: str = EMBED_MODEL,
        device: str | None = None,
        batch_size: int = EMBED_BATCH_SIZE,
        index_dir: Path | None = FAISS_INDEX_DIR,
        force_rebuild: bool = False,
        **kwargs: Any,
    ) -> "RAGBot":
        """Construct a RAGBot backed by a persisted DualFaissStore."""
        store = DualFaissStore.build_or_load(
            df_train=df_train,
            embed_model_name=embed_model_name,
            device=device,
            batch_size=batch_size,
            index_dir=index_dir,
            force_rebuild=force_rebuild,
        )
        return cls(llm_client=llm_client, store=store, **kwargs)

    def query(self, user_query: str) -> dict[str, Any]:
        """Run full RAG pipeline: embed -> FAISS retrieve (Q&A + Policies) -> generate."""
        retrieved_qa, retrieved_intents, retrieved_policies, retrieval_latency = self.store.retrieve(
            user_query,
            top_k=self.top_k,
            policy_top_k=self.policy_top_k,
        )

        policy_block = "\n".join(f"- {p}" for p in retrieved_policies)
        qa_block = "\n\n".join(f"Example {i + 1}:\n{doc}" for i, doc in enumerate(retrieved_qa))

        system_prompt = (
            "You are a helpful customer support assistant. Answer the customer's query using "
            "ONLY the retrieved company policies and support examples below. "
            "Be direct in addressing every part of the customer's request, cite exact policy "
            "details when relevant, and NEVER invent order statuses, ticket numbers, refund amounts, "
            "or policies not present in the provided context. Since you do not have live backend "
            "access, do not claim you have already executed an account action; instead guide the "
            "customer accurately using the context."
        )
        user_prompt = (
            f"Retrieved Company Policies:\n{policy_block}\n\n"
            f"Retrieved Support Examples:\n{qa_block}\n\n"
            f"Customer Query: {user_query}\n\n"
            "Response:"
        )

        llm_resp = self.llm.complete(
            prompt=user_prompt,
            system_prompt=system_prompt,
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        all_context = retrieved_policies + retrieved_qa
        total_latency = round(retrieval_latency + llm_resp.api_latency_seconds, 4)

        return {
            "bot_response": llm_resp.content,
            "latency_seconds": total_latency,
            "retrieval_latency_seconds": retrieval_latency,
            "llm_latency_seconds": llm_resp.api_latency_seconds,
            "rate_limit_wait_seconds": llm_resp.rate_limit_wait_seconds,
            "llm_calls": 1,
            "retrieved_intents": "|".join(retrieved_intents),
            "retrieved_texts": " ||| ".join(all_context),
        }
