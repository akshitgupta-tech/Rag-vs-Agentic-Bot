"""Tests for configuration helpers, backend support tools, and tool schemas."""

from __future__ import annotations

import copy
import random

import pytest

from src.config import (
    INTENT_TO_TOOL,
    MOCK_ORDERS_ORIGINAL,
    POLICIES,
    format_split_ratio,
    get_api_key,
    get_device,
)
from src.tool_schemas import TOOL_SCHEMAS
from src.tools import (
    cancel_order,
    check_order_status,
    check_payment,
    escalate_to_human,
    log_complaint,
    process_refund,
)


def test_format_split_ratio_rounds_cleanly():
    assert format_split_ratio(0.80) == "80/20"
    assert format_split_ratio(0.70) == "70/30"


def test_get_api_key_reads_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-123")
    assert get_api_key() == "test-key-123"


def test_get_api_key_raises_when_unset(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        get_api_key()


def test_get_device_returns_supported_target():
    assert get_device() in ("cpu", "cuda")


def test_tool_schemas_match_registered_intent_tools():
    schema_names = {item["function"]["name"] for item in TOOL_SCHEMAS}
    assert schema_names == set(INTENT_TO_TOOL.values())


def test_order_tools_require_explicit_order_id():
    orders = copy.deepcopy(MOCK_ORDERS_ORIGINAL)
    for fn in (check_order_status, process_refund, cancel_order):
        res = fn(None, orders)
        assert res["success"] is False
        assert res["error"] == "missing_order_id"
    assert orders == MOCK_ORDERS_ORIGINAL


def test_check_payment_validates_user_id():
    unknown = check_payment("USR999")
    assert unknown["success"] is False
    assert unknown["error"] == "user_not_found"

    known = check_payment("USR001")
    assert known["success"] is True
    assert "UPI" in known["message"]


def test_cancel_order_respects_status_and_state_isolation():
    orders = copy.deepcopy(MOCK_ORDERS_ORIGINAL)
    delivered = cancel_order("ORD003", orders)
    assert delivered["success"] is False
    assert delivered["error"] == "already_delivered"

    ok = cancel_order("ORD002", orders, rng=random.Random(0))
    assert ok["success"] is True
    assert orders["ORD002"]["status"] == "cancelled"
    assert MOCK_ORDERS_ORIGINAL["ORD002"]["status"] == "processing"


def test_escalate_and_complaint_include_policy_slas():
    esc = escalate_to_human("Need human support", rng=random.Random(1))
    cmp = log_complaint("Late delivery", user_id="USR002", rng=random.Random(1))
    assert esc["success"] is True and POLICIES["support_hours"] in esc["message"]
    assert cmp["success"] is True and "Priya" in cmp["message"] and POLICIES["complaint_sla"] in cmp["message"]
