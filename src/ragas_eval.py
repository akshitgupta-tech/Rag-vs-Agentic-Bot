"""RAGAS-based evaluation engine combining atomic-claim LLM extraction with local embeddings."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CACHE_DIR,
    EMBED_MODEL,
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    JUDGE_TEMPERATURE,
    POLICIES_TEXT,
    get_device,
)
from src.llm import LLMCallError, LLMClient
from src.metrics import (
    add_nlg_metrics,
    build_summary_table,
    compute_answer_correctness,
    compute_context_precision,
    compute_factual_f1,
    compute_ragas_composite,
    compute_tool_correct_exact,
    compute_tool_f1,
    generate_conclusion,
    parse_pipe_set,
)
from src.vector_store import encode_normalized


def compute_input_fingerprint(
    df_rag: pd.DataFrame,
    df_agentic: pd.DataFrame,
    judge_model: str,
    embed_model: str = EMBED_MODEL,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for RAGAS cache invalidation."""
    hasher = hashlib.sha256()
    hasher.update(f"ragas_v1|{judge_model}|{embed_model}".encode("utf-8"))
    for df in (df_rag, df_agentic):
        cols = [
            c
            for c in ("id", "instruction", "bot_response", "retrieved_texts", "reasoning_trace")
            if c in df.columns
        ]
        payload = df[cols].to_json(orient="records").encode("utf-8")
        hasher.update(payload)
    return hasher.hexdigest()[:12]


def _progress_wrapper(enabled: bool) -> Any:
    if enabled:
        from tqdm import tqdm

        return tqdm
    return lambda iterable, **kwargs: iterable


def _safe_mean(series: pd.Series) -> float:
    valid = series.dropna()
    return float(valid.mean()) if len(valid) else float("nan")


def _safe_std(series: pd.Series) -> float:
    valid = series.dropna()
    return float(valid.std(ddof=1)) if len(valid) > 1 else 0.0


class RagasEvaluator:
    """Computes continuous RAGAS metrics for both RAG and Agentic benchmark runs.

    Metrics implemented per Es et al. (2023):
    - Faithfulness: fraction of atomic claims supported by full grounding context
    - Answer Relevancy: mean cosine similarity between 3 reverse-engineered questions and the query
    - Answer Semantic Similarity: cosine similarity between bot response and reference embeddings
    - Answer Correctness: 0.75 * atomic Factual F1 + 0.25 * Semantic Similarity
    - Context Precision@3 (RAG): Mean Average Precision over retrieved Q&A chunks
    - Tool Call F1 (Agentic): set-level F1 between expected and invoked tools
    """

    def __init__(
        self,
        llm_client: LLMClient,
        embedder: Any | None = None,
        judge_model: str = JUDGE_MODEL,
        embed_model_name: str = EMBED_MODEL,
        cache_dir: Path | None = CACHE_DIR,
    ) -> None:
        self.llm = llm_client
        self._embedder = embedder
        self.judge_model = judge_model
        self.embed_model_name = embed_model_name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embed_model_name, device=get_device())
        return self._embedder

    @staticmethod
    def _extract_agentic_context(row: pd.Series | dict[str, Any]) -> str:
        tool_text = ""
        try:
            trace = json.loads(str(row.get("reasoning_trace", "{}")))
            outputs = trace.get("tool_outputs", [])
            tool_text = "\n".join(outputs) if isinstance(outputs, list) else str(outputs)
        except (json.JSONDecodeError, TypeError, ValueError):
            tool_text = ""
        return f"Company Policies:\n{POLICIES_TEXT}\n\nTool Outputs:\n{tool_text or '(No tools executed)'}"

    def _call_ragas_llm(self, prompt: str, json_retries: int = 2) -> dict[str, Any] | None:
        effort = "low" if "gpt-oss" in self.judge_model.lower() else None
        for _ in range(json_retries):
            try:
                resp = self.llm.complete(
                    prompt=prompt,
                    system_prompt="You are a strict RAGAS evaluator. Return concise valid JSON only.",
                    model=self.judge_model,
                    max_tokens=JUDGE_MAX_TOKENS,
                    temperature=JUDGE_TEMPERATURE,
                    reasoning_effort=effort,
                    response_format={"type": "json_object"},
                )
            except LLMCallError:
                return None

            cleaned = resp.content.replace("```json", "").replace("```", "").strip()
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if not match:
                continue
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
        return None

    def score_single_response(
        self,
        instruction: str,
        expected_intents: str,
        ground_truth: str,
        bot_response: str,
        grounding_context: str,
        is_rag: bool,
        retrieved_intents: str | None = None,
    ) -> dict[str, float]:
        """Run RAGAS decomposition + local embedding similarities for one response."""
        expected_set = parse_pipe_set(expected_intents)
        intents_readable = ", ".join(i.replace("_", " ") for i in sorted(expected_set))

        # Deterministic Answer Semantic Similarity via local embeddings
        pair_embs = encode_normalized(self.embedder, [bot_response, ground_truth], batch_size=2)
        sem_sim = float(np.clip(float(pair_embs[0] @ pair_embs[1]), 0.0, 1.0))

        # Deterministic Context Precision@3 using ground-truth Bitext intent labels when available
        det_ctx_precision = float("nan")
        if is_rag and retrieved_intents:
            ret_list = [x.strip() for x in str(retrieved_intents).split("|") if x.strip()]
            if ret_list and expected_set:
                det_ctx_precision = compute_context_precision([x in expected_set for x in ret_list[:3]])

        prompt = (
            "Perform strict RAGAS evaluation decomposition for this customer support response.\n\n"
            f"Customer Query: {instruction}\n"
            f"Expected Intent(s): {intents_readable}\n"
            f"Reference Answer: {ground_truth}\n\n"
            f"Grounding Context:\n{grounding_context}\n\n"
            f"Bot Response:\n{bot_response}\n\n"
            "Instructions:\n"
            "1. Decompose Bot Response into 3 to 8 atomic factual or procedural claims. Count how many are "
            "explicitly supported verbatim or logically entailed by Grounding Context or Customer Query "
            "(strictly mark illustrative examples, extra advice, or unstated steps as NOT supported).\n"
            "2. Write 3 concise customer questions that Bot Response directly answers (infer from Bot Response alone).\n"
            "3. Compare atomic factual/action points in Bot Response vs Reference Answer + Expected Intent(s): "
            "return integer counts tp (correctly addressed points), fp (extra/unsupported points), fn (missed points/actions).\n"
            "\nReturn JSON with exact keys:\n"
            '- "claims_supported": int\n'
            '- "claims_total": int (>= 1)\n'
            '- "generated_questions": [str, str, str]\n'
            '- "factual_overlap": {"tp": int, "fp": int, "fn": int}'
        )

        data = self._call_ragas_llm(prompt)
        if not data:
            return {
                "faithfulness": float("nan"),
                "answer_relevancy": float("nan"),
                "factual_f1": float("nan"),
                "semantic_similarity": round(sem_sim, 4),
                "answer_correctness": float("nan"),
                "context_precision": round(det_ctx_precision, 4) if not np.isnan(det_ctx_precision) else float("nan"),
                "ragas_score": float("nan"),
            }

        try:
            c_total = max(1, int(data.get("claims_total", 0)))
            c_supp = max(0, min(c_total, int(data.get("claims_supported", 0))))
            faithfulness = c_supp / c_total
        except (TypeError, ValueError):
            faithfulness = float("nan")

        gen_qs = [str(q).strip() for q in (data.get("generated_questions") or []) if str(q).strip()]
        if gen_qs:
            q_embs = encode_normalized(self.embedder, [instruction, *gen_qs], batch_size=len(gen_qs) + 1)
            sims = np.clip(q_embs[1:] @ q_embs[0], 0.0, 1.0)
            ans_relevancy = float(np.mean(sims))
        else:
            ans_relevancy = float("nan")

        fo = data.get("factual_overlap") if isinstance(data.get("factual_overlap"), dict) else {}
        try:
            tp = max(0, int(fo.get("tp", 0)))
            fp = max(0, int(fo.get("fp", 0)))
            fn = max(0, int(fo.get("fn", 0)))
            factual_f1 = compute_factual_f1(tp, fp, fn)
        except (TypeError, ValueError):
            factual_f1 = float("nan")

        ans_correctness = compute_answer_correctness(factual_f1, sem_sim)
        ctx_precision = det_ctx_precision
        composite = compute_ragas_composite(faithfulness, ans_relevancy, ans_correctness)

        return {
            "faithfulness": round(faithfulness, 4) if not np.isnan(faithfulness) else float("nan"),
            "answer_relevancy": round(ans_relevancy, 4) if not np.isnan(ans_relevancy) else float("nan"),
            "factual_f1": round(factual_f1, 4) if not np.isnan(factual_f1) else float("nan"),
            "semantic_similarity": round(sem_sim, 4),
            "answer_correctness": round(ans_correctness, 4) if not np.isnan(ans_correctness) else float("nan"),
            "context_precision": round(ctx_precision, 4) if not np.isnan(ctx_precision) else float("nan"),
            "ragas_score": round(composite, 4) if not np.isnan(composite) else float("nan"),
        }

    def evaluate(
        self,
        df_rag: pd.DataFrame,
        df_agentic: pd.DataFrame,
        show_progress: bool = False,
    ) -> dict[str, Any]:
        """Run full RAGAS evaluation across both result CSVs with per-row resumable caching."""
        df_rag = df_rag.sort_values("id").reset_index(drop=True)
        df_agentic = df_agentic.sort_values("id").reset_index(drop=True)

        if df_rag["id"].tolist() != df_agentic["id"].tolist():
            raise ValueError("ID mismatch between RAG and Agentic result files.")

        if "rouge1" not in df_rag.columns or "bleu" not in df_rag.columns:
            df_rag = add_nlg_metrics(df_rag)
        if "rouge1" not in df_agentic.columns or "bleu" not in df_agentic.columns:
            df_agentic = add_nlg_metrics(df_agentic)

        for df in (df_rag, df_agentic):
            if "expected_intents" not in df.columns:
                df["expected_intents"] = df["intent"]

        fingerprint = compute_input_fingerprint(
            df_rag, df_agentic, self.judge_model, self.embed_model_name
        )
        cache_path = (
            self.cache_dir / f"ragas_scores_{fingerprint}.csv"
            if self.cache_dir is not None
            else None
        )

        core_cols = [
            "rag_faithfulness",
            "rag_answer_relevancy",
            "rag_answer_correctness",
            "agentic_faithfulness",
            "agentic_answer_relevancy",
            "agentic_answer_correctness",
        ]

        if cache_path is not None and cache_path.exists():
            df_existing = pd.read_csv(cache_path)
            valid_mask = ~df_existing[core_cols].isna().any(axis=1)
            df_valid = df_existing[valid_mask]
            done_ids = set(df_valid["id"].tolist())
            rows_out = df_valid.to_dict(orient="records")
        else:
            done_ids = set()
            rows_out = []

        iterator = _progress_wrapper(show_progress)
        pending = [idx for idx, r in df_rag.iterrows() if r["id"] not in done_ids]

        for idx in iterator(pending, total=len(pending), desc="RAGAS evaluation"):
            r_rag = df_rag.iloc[idx]
            r_agt = df_agentic.iloc[idx]

            rag_sc = self.score_single_response(
                instruction=str(r_rag["instruction"]),
                expected_intents=str(r_rag["expected_intents"]),
                ground_truth=str(r_rag["ground_truth"]),
                bot_response=str(r_rag["bot_response"]),
                grounding_context=str(r_rag.get("retrieved_texts", "") or ""),
                is_rag=True,
                retrieved_intents=str(r_rag.get("retrieved_intents", "") or ""),
            )
            agt_sc = self.score_single_response(
                instruction=str(r_agt["instruction"]),
                expected_intents=str(r_agt["expected_intents"]),
                ground_truth=str(r_agt["ground_truth"]),
                bot_response=str(r_agt["bot_response"]),
                grounding_context=self._extract_agentic_context(r_agt),
                is_rag=False,
            )

            rows_out.append(
                {
                    "id": int(r_rag["id"]),
                    "intent": str(r_rag["intent"]),
                    "is_multi_step": bool(r_rag["is_multi_step"]),
                    "rag_faithfulness": rag_sc["faithfulness"],
                    "rag_answer_relevancy": rag_sc["answer_relevancy"],
                    "rag_factual_f1": rag_sc["factual_f1"],
                    "rag_semantic_similarity": rag_sc["semantic_similarity"],
                    "rag_answer_correctness": rag_sc["answer_correctness"],
                    "rag_context_precision": rag_sc["context_precision"],
                    "rag_ragas_score": rag_sc["ragas_score"],
                    "agentic_faithfulness": agt_sc["faithfulness"],
                    "agentic_answer_relevancy": agt_sc["answer_relevancy"],
                    "agentic_factual_f1": agt_sc["factual_f1"],
                    "agentic_semantic_similarity": agt_sc["semantic_similarity"],
                    "agentic_answer_correctness": agt_sc["answer_correctness"],
                    "agentic_ragas_score": agt_sc["ragas_score"],
                }
            )
            if cache_path is not None:
                pd.DataFrame(rows_out).sort_values("id").to_csv(cache_path, index=False)

        df_ragas = pd.DataFrame(rows_out).sort_values("id").reset_index(drop=True)

        # Refresh deterministic ground-truth Context Precision@3 for all RAG rows
        if "retrieved_intents" in df_rag.columns:
            det_cp = []
            for _, r in df_rag.iterrows():
                exp_set = parse_pipe_set(r["expected_intents"])
                ret_list = [x.strip() for x in str(r["retrieved_intents"]).split("|") if x.strip()]
                det_cp.append(
                    round(compute_context_precision([x in exp_set for x in ret_list[:3]]), 4)
                    if ret_list and exp_set
                    else float("nan")
                )
            df_ragas["rag_context_precision"] = det_cp
            if cache_path is not None:
                df_ragas.to_csv(cache_path, index=False)

        df_agentic = df_agentic.copy()
        df_agentic["tool_f1"] = df_agentic.apply(compute_tool_f1, axis=1)
        df_agentic["tool_correct"] = df_agentic.apply(compute_tool_correct_exact, axis=1)

        ms_mask = df_ragas["is_multi_step"].astype(bool)
        ss_mask = ~ms_mask

        rag_faith = _safe_mean(df_ragas["rag_faithfulness"])
        agt_faith = _safe_mean(df_ragas["agentic_faithfulness"])

        metrics: dict[str, Any] = {
            "judge_model": self.judge_model,
            "n_queries": len(df_rag),
            "n_multi_step": int(ms_mask.sum()),
            "rag_faithfulness": rag_faith,
            "rag_faithfulness_sd": _safe_std(df_ragas["rag_faithfulness"]),
            "agentic_faithfulness": agt_faith,
            "agentic_faithfulness_sd": _safe_std(df_ragas["agentic_faithfulness"]),
            "rag_unsupported_rate": round((1.0 - rag_faith) * 100.0, 1) if not np.isnan(rag_faith) else float("nan"),
            "agentic_unsupported_rate": round((1.0 - agt_faith) * 100.0, 1) if not np.isnan(agt_faith) else float("nan"),
            "rag_answer_relevancy": _safe_mean(df_ragas["rag_answer_relevancy"]),
            "rag_answer_relevancy_sd": _safe_std(df_ragas["rag_answer_relevancy"]),
            "agentic_answer_relevancy": _safe_mean(df_ragas["agentic_answer_relevancy"]),
            "agentic_answer_relevancy_sd": _safe_std(df_ragas["agentic_answer_relevancy"]),
            "rag_answer_correctness": _safe_mean(df_ragas["rag_answer_correctness"]),
            "rag_answer_correctness_sd": _safe_std(df_ragas["rag_answer_correctness"]),
            "agentic_answer_correctness": _safe_mean(df_ragas["agentic_answer_correctness"]),
            "agentic_answer_correctness_sd": _safe_std(df_ragas["agentic_answer_correctness"]),
            "rag_semantic_similarity": _safe_mean(df_ragas["rag_semantic_similarity"]),
            "rag_semantic_similarity_sd": _safe_std(df_ragas["rag_semantic_similarity"]),
            "agentic_semantic_similarity": _safe_mean(df_ragas["agentic_semantic_similarity"]),
            "agentic_semantic_similarity_sd": _safe_std(df_ragas["agentic_semantic_similarity"]),
            "rag_multistep_ragas": _safe_mean(df_ragas.loc[ms_mask, "rag_ragas_score"]),
            "rag_multistep_ragas_sd": _safe_std(df_ragas.loc[ms_mask, "rag_ragas_score"]),
            "agentic_multistep_ragas": _safe_mean(df_ragas.loc[ms_mask, "agentic_ragas_score"]),
            "agentic_multistep_ragas_sd": _safe_std(df_ragas.loc[ms_mask, "agentic_ragas_score"]),
            "rag_context_precision": _safe_mean(df_ragas["rag_context_precision"]),
            "rag_context_precision_sd": _safe_std(df_ragas["rag_context_precision"]),
            "agentic_tool_f1": float(df_agentic["tool_f1"].mean()),
            "agentic_tool_hits": int(df_agentic["tool_correct"].sum()),
            "rag_latency_mean": float(df_rag["latency_seconds"].mean()),
            "rag_latency_median": float(df_rag["latency_seconds"].median()),
            "agentic_latency_mean": float(df_agentic["latency_seconds"].mean()),
            "agentic_latency_median": float(df_agentic["latency_seconds"].median()),
            "rag_retrieval_latency_mean": float(df_rag["retrieval_latency_seconds"].mean())
            if "retrieval_latency_seconds" in df_rag.columns
            else 0.0,
            "rag_llm_latency_mean": float(df_rag["llm_latency_seconds"].mean())
            if "llm_latency_seconds" in df_rag.columns
            else float(df_rag["latency_seconds"].mean()),
            "agentic_tool_latency_mean": float(df_agentic["tool_latency_seconds"].mean())
            if "tool_latency_seconds" in df_agentic.columns
            else 0.0,
            "agentic_llm_latency_mean": float(df_agentic["llm_latency_seconds"].mean())
            if "llm_latency_seconds" in df_agentic.columns
            else float(df_agentic["latency_seconds"].mean()),
            "agentic_avg_llm_calls": float(df_agentic["llm_calls"].mean())
            if "llm_calls" in df_agentic.columns
            else 2.0,
            "rag_bleu": float(df_rag.loc[ss_mask, "bleu"].mean()) if ss_mask.any() else float(df_rag["bleu"].mean()),
            "rag_rouge1": float(df_rag.loc[ss_mask, "rouge1"].mean()) if ss_mask.any() else float(df_rag["rouge1"].mean()),
            "rag_rougeL": float(df_rag.loc[ss_mask, "rougeL"].mean()) if ss_mask.any() else float(df_rag["rougeL"].mean()),
            "agentic_bleu": float(df_agentic.loc[ss_mask, "bleu"].mean()) if ss_mask.any() else float(df_agentic["bleu"].mean()),
            "agentic_rouge1": float(df_agentic.loc[ss_mask, "rouge1"].mean()) if ss_mask.any() else float(df_agentic["rouge1"].mean()),
            "agentic_rougeL": float(df_agentic.loc[ss_mask, "rougeL"].mean()) if ss_mask.any() else float(df_agentic["rougeL"].mean()),
            "judge_nan_count": int(
                df_ragas[
                    [
                        "rag_faithfulness",
                        "rag_answer_relevancy",
                        "rag_answer_correctness",
                        "agentic_faithfulness",
                        "agentic_answer_relevancy",
                        "agentic_answer_correctness",
                    ]
                ]
                .isna()
                .sum()
                .sum()
            ),
        }

        summary_df = build_summary_table(metrics)
        conclusion_text = generate_conclusion(metrics)

        return {
            "metrics": metrics,
            "summary_df": summary_df,
            "conclusion_text": conclusion_text,
            "df_rag": df_rag,
            "df_agentic": df_agentic,
            "df_ragas": df_ragas,
        }
