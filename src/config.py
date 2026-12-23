"""Shared configuration, policies, mock backend data, and runtime helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Repository paths
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = RESULTS_DIR / "data"
PLOTS_DIR = RESULTS_DIR / "plots"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
FAISS_INDEX_DIR = ARTIFACTS_DIR / "faiss_index"
CACHE_DIR = ARTIFACTS_DIR / "eval_cache"

BENCHMARK_CSV = DATA_DIR / "benchmark_queries.csv"
RAG_RESULTS_CSV = DATA_DIR / "rag_results.csv"
AGENTIC_RESULTS_CSV = DATA_DIR / "agentic_results.csv"
SUMMARY_CSV = DATA_DIR / "benchmark_summary.csv"
CONCLUSION_TXT = RESULTS_DIR / "conclusion.txt"

# Controlled experiment hyperparameters shared across both architectures
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BOT_MODEL = os.environ.get("BOT_MODEL", "qwen/qwen3.8-27b")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "openai/gpt-oss-20b")
BOT_TEMPERATURE = 0.1
BOT_MAX_TOKENS = 512
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 2048
EMBED_BATCH_SIZE = 256
TOP_K = 3
TRAIN_RATIO = 0.80
RANDOM_SEED = 42
DEFAULT_PER_INTENT = 5
DEFAULT_NUM_MULTISTEP = 6

TARGET_INTENTS: tuple[str, ...] = (
    "track_order",
    "get_refund",
    "cancel_order",
    "payment_issue",
    "contact_human_agent",
    "complaint",
)

# Shared policy knowledge available to both the RAG bot and the Agentic bot
POLICIES: dict[str, Any] = {
    "refund_window": "30 days from purchase",
    "cancellation_fee": "No fee if cancelled within 24 hours",
    "delivery_standard": "5-7 business days",
    "delivery_express": "2-3 business days",
    "payment_methods": ["credit card", "debit card", "PayPal", "UPI"],
    "return_condition": "Item must be unused and in original packaging",
    "support_hours": "Monday to Friday, 9 AM to 6 PM IST",
    "complaint_sla": "Complaints are reviewed within 48 hours",
    "support_phone": "+91-1800-555-0199",
    "support_email": "support@shopdemo.com",
    "website_url": "https://shopdemo.com",
}

POLICIES_TEXT: str = json.dumps(POLICIES, indent=2)

# Immutable reference tables — stateful tool calls operate on a per-query deep copy
MOCK_ORDERS_ORIGINAL: dict[str, dict[str, Any]] = {
    "ORD001": {"status": "shipped", "eta": "2 days", "item": "Laptop", "amount": 54999},
    "ORD002": {"status": "processing", "eta": "5 days", "item": "Phone", "amount": 18999},
    "ORD003": {"status": "delivered", "eta": None, "item": "Headphones", "amount": 2999},
    "ORD004": {"status": "cancelled", "eta": None, "item": "Keyboard", "amount": 3499},
    "ORD005": {"status": "shipped", "eta": "1 day", "item": "Tablet", "amount": 24999},
}

MOCK_USERS: dict[str, dict[str, str]] = {
    "USR001": {"name": "Raj", "plan": "Premium", "email": "raj@email.com", "payment_method": "UPI"},
    "USR002": {"name": "Priya", "plan": "Basic", "email": "priya@email.com", "payment_method": "Credit Card"},
    "USR003": {"name": "Arjun", "plan": "Premium", "email": "arjun@email.com", "payment_method": "PayPal"},
}

INTENT_TO_TOOL: dict[str, str] = {
    "track_order": "check_order_status",
    "get_refund": "process_refund",
    "cancel_order": "cancel_order",
    "payment_issue": "check_payment",
    "contact_human_agent": "escalate_to_human",
    "complaint": "log_complaint",
}


def format_split_ratio(train_ratio: float = TRAIN_RATIO) -> str:
    """Format a train/test split ratio as integer percentages (e.g. '80/20')."""
    train_pct = round(train_ratio * 100)
    test_pct = 100 - train_pct
    return f"{train_pct}/{test_pct}"


def get_device() -> str:
    """Return 'cuda' when a PyTorch CUDA GPU is available, otherwise 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def get_api_key(env_vars: tuple[str, ...] = ("GROQ_API_KEY",)) -> str:
    """Load the Groq API key from environment variables or Google Colab secrets."""
    for var in env_vars:
        val = os.environ.get(var)
        if val and val.strip():
            return val.strip()

    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        for var in env_vars:
            val = userdata.get(var)
            if val and str(val).strip():
                return str(val).strip()
    except ImportError:
        pass
    except Exception:
        pass

    raise RuntimeError(
        "Groq API key not found. Set the GROQ_API_KEY environment variable "
        "(or store GROQ_API_KEY in Google Colab Secrets)."
    )


def ensure_directories() -> None:
    """Create expected output and artifact directories if they do not exist."""
    for path in (DATA_DIR, PLOTS_DIR, FAISS_INDEX_DIR, CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)
