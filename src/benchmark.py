"""Benchmark dataset construction, 80/20 stratified splitting, and text sanitization."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BENCHMARK_CSV,
    INTENT_TO_TOOL,
    MOCK_ORDERS_ORIGINAL,
    MOCK_USERS,
    POLICIES,
    RANDOM_SEED,
    TARGET_INTENTS,
    TRAIN_RATIO,
)

# Synthetic secondary actions used to create multi-step queries.
# Each entry pairs (secondary_intent, text_suffix) and is only attached when
# secondary_intent != primary_intent so every multi-step row tests 2 distinct intents.
MULTI_STEP_ADDONS: list[tuple[str, str]] = [
    ("get_refund", "Also, please process a refund for order ORD001."),
    ("cancel_order", "And please cancel order ORD002 as well."),
    ("contact_human_agent", "Additionally, I want to speak to a human agent about order ORD003."),
    ("complaint", "Also, please log a complaint for user USR001 regarding this delay."),
    ("payment_issue", "And please check the payment method on file for user USR002 too."),
    ("track_order", "Also, can you check the current status of order ORD005?"),
]

_PLACEHOLDER_PATTERN = re.compile(r"\{\{[^}]+\}\}")

# Deterministic realistic substitutions for Bitext template placeholders
_STATIC_PLACEHOLDER_MAP: dict[str, str] = {
    "{{online order interaction}}": "My Orders",
    "{{order tracking}}": "Track Order",
    "{{order status}}": "Order Status",
    "{{cancel purchase}}": "Cancel Order",
    "{{online company portal info}}": "ShopDemo account portal",
    "{{company account}}": "ShopDemo account",
    "{{website url}}": POLICIES["website_url"],
    "{{customer support phone number}}": POLICIES["support_phone"],
    "{{customer support hours}}": POLICIES["support_hours"],
    "{{customer support email}}": POLICIES["support_email"],
    "{{currency symbol}}": "Rs.",
    "{{eta}}": POLICIES["delivery_standard"],
    "{{tracking number}}": "TRK-90210",
    "{{email address}}": "customer@email.com",
    "{{person name}}": "Customer",
    "{{account category}}": "Standard",
    "{{account type}}": "Personal",
    "{{delivery city}}": "Bengaluru",
    "{{delivery country}}": "India",
}


def clean_placeholders(
    text: str,
    order_id: str | None = None,
    user_id: str | None = None,
) -> str:
    """Replace Bitext `{{...}}` template tokens with realistic, consistent values."""
    if not isinstance(text, str):
        return ""

    chosen_order = order_id or "ORD001"
    order_info = MOCK_ORDERS_ORIGINAL.get(chosen_order, MOCK_ORDERS_ORIGINAL["ORD001"])
    chosen_user = user_id or "USR001"
    user_info = MOCK_USERS.get(chosen_user, MOCK_USERS["USR001"])

    def _replace(match: re.Match[str]) -> str:
        raw_token = match.group(0)
        key = raw_token.lower().strip()
        if key in ("{{order number}}", "{{purchase number}}"):
            return chosen_order
        if key in ("{{refund amount}}", "{{money amount}}", "{{amount}}"):
            return f"{order_info['amount']:,}"
        if key in ("{{client first name}}", "{{client last name}}", "{{customer name}}"):
            return user_info["name"]
        if key in _STATIC_PLACEHOLDER_MAP:
            return _STATIC_PLACEHOLDER_MAP[key]
        # Generic fallback: strip braces and convert to readable lowercase phrase
        inner = raw_token[2:-2].strip()
        return inner.lower()

    cleaned = _PLACEHOLDER_PATTERN.sub(_replace, text)
    # Fix duplicated order IDs occasionally present in Bitext ("ORD001 ORD001")
    cleaned = re.sub(r"\b(ORD\d{3})\s+\1\b", r"\1", cleaned)
    # Fix accidental double currency symbols ("$Rs." -> "Rs.")
    cleaned = cleaned.replace("$Rs.", "Rs.")
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def load_and_split_bitext(
    train_ratio: float = TRAIN_RATIO,
    random_seed: int = RANDOM_SEED,
    exclude_offensive: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Bitext customer support dataset and perform a clean stratified split."""
    from datasets import load_dataset

    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    df_full = ds["train"].to_pandas()

    if exclude_offensive and "flags" in df_full.columns:
        df_full = df_full[~df_full["flags"].fillna("").str.contains("W", regex=False)].copy()

    df_train, df_holdout = train_test_split(
        df_full,
        test_size=round(1.0 - train_ratio, 6),
        stratify=df_full["intent"],
        random_state=random_seed,
    )
    return df_train.reset_index(drop=True), df_holdout.reset_index(drop=True)


def build_benchmark_dataframe(
    df_holdout: pd.DataFrame,
    per_intent: int = 10,
    num_multi_step: int = 10,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Build a clean, placeholder-free 60-query benchmark from the held-out split.

    Guarantees:
    - Zero overlap with the training split
    - Zero raw `{{...}}` placeholders in instructions or ground_truth
    - Accurate `expected_intents` and `expected_tools` columns covering ALL intents
      (including both primary and secondary actions on multi-step queries)
    """
    rng = random.Random(random_seed)
    order_ids = list(MOCK_ORDERS_ORIGINAL.keys())
    user_ids = list(MOCK_USERS.keys())

    frames: list[pd.DataFrame] = []
    for intent in TARGET_INTENTS:
        subset = df_holdout[df_holdout["intent"] == intent].copy()
        n = min(per_intent, len(subset))
        frames.append(subset.sample(n, random_state=random_seed))

    df_bench = pd.concat(frames, ignore_index=True)
    df_bench = df_bench[["instruction", "response", "intent", "category"]].copy()
    df_bench = df_bench.rename(columns={"response": "ground_truth"})
    df_bench.insert(0, "id", range(1, len(df_bench) + 1))

    # Clean template placeholders deterministically using valid mock IDs
    cleaned_instructions: list[str] = []
    cleaned_ground_truths: list[str] = []
    for idx, row in df_bench.iterrows():
        # Cycle only non-cancelled/non-delivered orders for cancel/track where appropriate,
        # while still exercising all 5 mock orders across the benchmark.
        assigned_order = order_ids[idx % len(order_ids)]
        assigned_user = user_ids[idx % len(user_ids)]
        cleaned_instructions.append(
            clean_placeholders(row["instruction"], order_id=assigned_order, user_id=assigned_user)
        )
        cleaned_ground_truths.append(
            clean_placeholders(row["ground_truth"], order_id=assigned_order, user_id=assigned_user)
        )

    df_bench["instruction"] = cleaned_instructions
    df_bench["ground_truth"] = cleaned_ground_truths
    df_bench["is_multi_step"] = False
    df_bench["expected_intents"] = df_bench["intent"]
    df_bench["expected_tools"] = df_bench["intent"].map(INTENT_TO_TOOL)

    # Select balanced indices across intents for synthetic multi-step queries
    if num_multi_step > 0:
        selected_indices = sorted(
            rng.sample(list(df_bench.index), min(num_multi_step, len(df_bench)))
        )
        addon_cursor = 0
        for idx in selected_indices:
            primary_intent = df_bench.at[idx, "intent"]
            # Pick a secondary intent guaranteed to differ from primary_intent
            for offset in range(len(MULTI_STEP_ADDONS)):
                sec_intent, suffix = MULTI_STEP_ADDONS[(addon_cursor + offset) % len(MULTI_STEP_ADDONS)]
                if sec_intent != primary_intent:
                    addon_cursor = (addon_cursor + offset + 1) % len(MULTI_STEP_ADDONS)
                    break

            orig_instr = df_bench.at[idx, "instruction"].rstrip(" .")
            joiner = "?" if df_bench.at[idx, "instruction"].strip().endswith("?") else "."
            if orig_instr.endswith("?"):
                new_instr = f"{orig_instr} {suffix}"
            else:
                new_instr = f"{orig_instr}{joiner} {suffix}"

            df_bench.at[idx, "instruction"] = new_instr
            df_bench.at[idx, "is_multi_step"] = True
            df_bench.at[idx, "expected_intents"] = f"{primary_intent}|{sec_intent}"
            df_bench.at[idx, "expected_tools"] = (
                f"{INTENT_TO_TOOL[primary_intent]}|{INTENT_TO_TOOL[sec_intent]}"
            )

    return df_bench


def create_or_load_benchmark(
    df_holdout: pd.DataFrame | None = None,
    output_path: Path = BENCHMARK_CSV,
    force_rebuild: bool = False,
    per_intent: int | None = None,
    num_multi_step: int | None = None,
) -> pd.DataFrame:
    """Load existing benchmark CSV or build and persist a fresh one from df_holdout."""
    from src.config import DEFAULT_NUM_MULTISTEP, DEFAULT_PER_INTENT

    output_path = Path(output_path)
    if output_path.exists() and not force_rebuild:
        return pd.read_csv(output_path)
    if df_holdout is None:
        raise ValueError("df_holdout is required when benchmark CSV does not exist or force_rebuild=True.")

    df_bench = build_benchmark_dataframe(
        df_holdout,
        per_intent=per_intent if per_intent is not None else DEFAULT_PER_INTENT,
        num_multi_step=num_multi_step if num_multi_step is not None else DEFAULT_NUM_MULTISTEP,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_bench.to_csv(output_path, index=False)
    return df_bench
