"""Shared lightweight test doubles for offline unit and integration tests."""

from __future__ import annotations

import numpy as np

from src.llm import LLMClient, LLMResponse


class FakeEmbedder:
    """Deterministic hash-bag embedder for fast offline FAISS tests."""

    dim = 32

    def encode(
        self,
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        vecs = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for tok in str(text).lower().split():
                vecs[i, hash(tok) % self.dim] += 1.0
            norm = np.linalg.norm(vecs[i])
            if norm > 0 and normalize_embeddings:
                vecs[i] /= norm
        return vecs


class FakeLLMClient(LLMClient):
    """Scripted LLMClient for testing bot and judge workflows without network calls."""

    def __init__(self, responses: list[LLMResponse | Exception]):
        super().__init__(client=object(), max_retries=1)
        self._responses = list(responses)
        self.recorded_messages: list[list[dict]] = []

    def chat(
        self,
        messages,
        model,
        max_tokens=512,
        temperature=0.1,
        tools=None,
        tool_choice=None,
        reasoning_effort=None,
        response_format=None,
    ):
        self.recorded_messages.append(messages)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt
