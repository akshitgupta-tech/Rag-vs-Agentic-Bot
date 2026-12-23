"""Cosine-normalized dual FAISS vector store for Q&A pairs and company policies."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd

from src.benchmark import clean_placeholders
from src.config import EMBED_BATCH_SIZE, EMBED_MODEL, FAISS_INDEX_DIR, POLICIES, get_device


def build_policy_chunks(policies: dict[str, Any] = POLICIES) -> list[str]:
    """Convert structured company policies into retrievable text chunks."""
    chunks: list[str] = []
    for key, value in policies.items():
        label = key.replace("_", " ").title()
        formatted = ", ".join(value) if isinstance(value, list) else str(value)
        chunks.append(f"Company Policy - {label}: {formatted}.")
    return chunks


def encode_normalized(
    embedder: Any,
    texts: list[str],
    batch_size: int = 256,
    show_progress: bool = False,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings for inner-product cosine search."""
    embs = embedder.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )
    arr = np.asarray(embs, dtype="float32")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


class DualFaissStore:
    """Persisted dual FAISS store indexing historical Q&A pairs and policy documents."""

    def __init__(
        self,
        embedder: Any,
        qa_index: faiss.Index,
        qa_documents: list[str],
        qa_intents: list[str],
        policy_index: faiss.Index,
        policy_chunks: list[str],
    ) -> None:
        self.embedder = embedder
        self.qa_index = qa_index
        self.qa_documents = qa_documents
        self.qa_intents = qa_intents
        self.policy_index = policy_index
        self.policy_chunks = policy_chunks

    @staticmethod
    def cache_exists(index_dir: Path) -> bool:
        return all(
            (index_dir / name).exists()
            for name in ("qa.faiss", "policy.faiss", "metadata.json")
        )

    def save(self, index_dir: Path) -> None:
        """Persist both FAISS indexes and chunk metadata to disk."""
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.qa_index, str(index_dir / "qa.faiss"))
        faiss.write_index(self.policy_index, str(index_dir / "policy.faiss"))
        with open(index_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "qa_documents": self.qa_documents,
                    "qa_intents": self.qa_intents,
                    "policy_chunks": self.policy_chunks,
                },
                f,
            )

    @classmethod
    def load(cls, index_dir: Path, embedder: Any) -> "DualFaissStore":
        """Load cached FAISS indexes and metadata from disk."""
        qa_index = faiss.read_index(str(index_dir / "qa.faiss"))
        policy_index = faiss.read_index(str(index_dir / "policy.faiss"))
        with open(index_dir / "metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(
            embedder=embedder,
            qa_index=qa_index,
            qa_documents=meta["qa_documents"],
            qa_intents=meta["qa_intents"],
            policy_index=policy_index,
            policy_chunks=meta["policy_chunks"],
        )

    @classmethod
    def build_or_load(
        cls,
        df_train: pd.DataFrame,
        embed_model_name: str = EMBED_MODEL,
        device: str | None = None,
        batch_size: int = EMBED_BATCH_SIZE,
        index_dir: Path | None = FAISS_INDEX_DIR,
        force_rebuild: bool = False,
    ) -> "DualFaissStore":
        """Load cached indexes if present, otherwise embed training Q&A pairs + policies."""
        from sentence_transformers import SentenceTransformer

        resolved_device = device or get_device()
        resolved_batch = batch_size if resolved_device == "cuda" else min(batch_size, 32)
        embedder = SentenceTransformer(embed_model_name, device=resolved_device)

        if index_dir is not None and not force_rebuild and cls.cache_exists(Path(index_dir)):
            return cls.load(Path(index_dir), embedder=embedder)

        qa_documents = [
            (
                f"Customer Query: {clean_placeholders(instr)}\n"
                f"Support Guidance: {clean_placeholders(resp)}"
            )
            for instr, resp in zip(df_train["instruction"], df_train["response"])
        ]
        qa_intents = df_train["intent"].astype(str).tolist()
        policy_chunks = build_policy_chunks(POLICIES)

        qa_embeddings = encode_normalized(
            embedder, qa_documents, batch_size=resolved_batch, show_progress=True
        )
        policy_embeddings = encode_normalized(
            embedder, policy_chunks, batch_size=resolved_batch, show_progress=False
        )

        qa_index = faiss.IndexFlatIP(qa_embeddings.shape[1])
        qa_index.add(qa_embeddings)

        policy_index = faiss.IndexFlatIP(policy_embeddings.shape[1])
        policy_index.add(policy_embeddings)

        store = cls(
            embedder=embedder,
            qa_index=qa_index,
            qa_documents=qa_documents,
            qa_intents=qa_intents,
            policy_index=policy_index,
            policy_chunks=policy_chunks,
        )
        if index_dir is not None:
            store.save(Path(index_dir))
        return store

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        policy_top_k: int = 3,
    ) -> tuple[list[str], list[str], list[str], float]:
        """Retrieve top Q&A pairs and top policy chunks with wall-clock timing."""
        t0 = time.perf_counter()
        q_emb = encode_normalized(self.embedder, [query], batch_size=1)

        k_qa = min(top_k, self.qa_index.ntotal)
        _, qa_idx = self.qa_index.search(q_emb, k_qa)
        retrieved_qa = [self.qa_documents[i] for i in qa_idx[0] if i >= 0]
        retrieved_intents = [self.qa_intents[i] for i in qa_idx[0] if i >= 0]

        k_pol = min(policy_top_k, self.policy_index.ntotal)
        _, pol_idx = self.policy_index.search(q_emb, k_pol)
        retrieved_policies = [self.policy_chunks[i] for i in pol_idx[0] if i >= 0]

        retrieval_latency = round(time.perf_counter() - t0, 4)
        return retrieved_qa, retrieved_intents, retrieved_policies, retrieval_latency
