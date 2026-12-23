"""Simulated backend customer-support tools operating on isolated per-query state."""

from __future__ import annotations

import random
import string
from typing import Any

from src.config import MOCK_USERS, POLICIES
from src.tool_schemas import TOOL_SCHEMAS

__all__ = [
    "TOOL_SCHEMAS",
    "cancel_order",
    "check_order_status",
    "check_payment",
    "escalate_to_human",
    "execute_tool",
    "log_complaint",
    "process_refund",
]


def _gen_ticket_id(prefix: str = "TKT", rng: random.Random | None = None) -> str:
    generator = rng or random
    return prefix + "".join(generator.choices(string.digits, k=5))


def _normalize_id(value: str | None) -> str:
    return (value or "").strip().upper()


def check_order_status(order_id: str | None, orders: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Look up the shipping status and ETA for an order."""
    oid = _normalize_id(order_id)
    if not oid:
        return {
            "success": False,
            "error": "missing_order_id",
            "message": "An order ID (e.g., ORD001) is required to check order status. Please ask the customer for their order ID.",
        }
    if oid in orders:
        order = orders[oid]
        eta_str = f", expected in {order['eta']}" if order["eta"] else ""
        return {
            "success": True,
            "message": (
                f"Order {oid} ({order['item']}, Rs.{order['amount']:,}) "
                f"is currently '{order['status']}'{eta_str}."
            ),
            "data": {"order_id": oid, **order},
        }
    return {
        "success": False,
        "error": "order_not_found",
        "message": f"Order {oid} was not found in our system.",
    }


def process_refund(
    order_id: str | None,
    orders: dict[str, dict[str, Any]],
    reason: str = "Customer request",
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Initiate a refund for an existing order."""
    oid = _normalize_id(order_id)
    if not oid:
        return {
            "success": False,
            "error": "missing_order_id",
            "message": (
                "An order ID is required before a refund can be processed. "
                f"Refunds are eligible within {POLICIES['refund_window']}; "
                "please ask the customer for their order ID."
            ),
        }
    if oid in orders:
        order = orders[oid]
        amount = order["amount"]
        ticket = _gen_ticket_id("REF", rng=rng)
        return {
            "success": True,
            "message": (
                f"Refund of Rs.{amount:,} initiated for order {oid} ({order['item']}). "
                f"Reference: {ticket}. Policy: {POLICIES['refund_window']}."
            ),
            "refund_id": ticket,
            "order_id": oid,
            "amount": amount,
            "reason": reason,
        }
    return {
        "success": False,
        "error": "order_not_found",
        "message": f"Order {oid} was not found. Cannot process refund.",
    }


def cancel_order(
    order_id: str | None,
    orders: dict[str, dict[str, Any]],
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Cancel an order if it has not already been delivered or cancelled."""
    oid = _normalize_id(order_id)
    if not oid:
        return {
            "success": False,
            "error": "missing_order_id",
            "message": (
                "An order ID is required to cancel an order. "
                f"Policy: {POLICIES['cancellation_fee']}. Please ask the customer for their order ID."
            ),
        }
    if oid not in orders:
        return {
            "success": False,
            "error": "order_not_found",
            "message": f"Order {oid} was not found. Cannot cancel.",
        }

    status = orders[oid]["status"]
    if status == "delivered":
        return {
            "success": False,
            "error": "already_delivered",
            "message": (
                f"Order {oid} ({orders[oid]['item']}) has already been delivered and cannot be cancelled. "
                f"Customer may request a return within {POLICIES['refund_window']} "
                f"({POLICIES['return_condition']})."
            ),
        }
    if status == "cancelled":
        return {
            "success": False,
            "error": "already_cancelled",
            "message": f"Order {oid} ({orders[oid]['item']}) is already cancelled.",
        }

    orders[oid]["status"] = "cancelled"
    ticket = _gen_ticket_id("CAN", rng=rng)
    return {
        "success": True,
        "message": (
            f"Order {oid} ({orders[oid]['item']}) cancelled. "
            f"Reference: {ticket}. {POLICIES['cancellation_fee']}."
        ),
        "cancellation_id": ticket,
        "order_id": oid,
    }


def check_payment(user_id: str | None = None) -> dict[str, Any]:
    """Check a customer's saved payment method or return accepted payment options."""
    uid = _normalize_id(user_id)
    accepted = ", ".join(POLICIES["payment_methods"])
    if not uid:
        return {
            "success": True,
            "message": (
                f"Accepted payment methods: {accepted}. "
                "Please share your user ID (e.g., USR001) to check your payment method on file, "
                "or verify your card limit and retry."
            ),
            "accepted_methods": POLICIES["payment_methods"],
        }
    if uid in MOCK_USERS:
        user = MOCK_USERS[uid]
        return {
            "success": True,
            "message": (
                f"Payment method on file for {user['name']} ({uid}): {user['payment_method']}. "
                f"Accepted payment methods: {accepted}."
            ),
            "user_id": uid,
            "payment_method": user["payment_method"],
        }
    return {
        "success": False,
        "error": "user_not_found",
        "message": (
            f"User {uid} was not found. Accepted payment methods: {accepted}. "
            "Please verify your user ID."
        ),
    }


def escalate_to_human(issue: str, rng: random.Random | None = None) -> dict[str, Any]:
    """Create a human-agent escalation ticket."""
    clean_issue = (issue or "Customer requested human assistance").strip()[:200]
    ticket = _gen_ticket_id("AGT", rng=rng)
    return {
        "success": True,
        "message": (
            f"Escalation ticket #{ticket} created. Issue: '{clean_issue}'. "
            f"Expected response within 2 hours during {POLICIES['support_hours']}."
        ),
        "ticket_id": ticket,
    }


def log_complaint(
    complaint: str,
    user_id: str | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Log a customer complaint and return a tracking ID."""
    clean_complaint = (complaint or "Customer complaint").strip()[:200]
    uid = _normalize_id(user_id)
    user_label = MOCK_USERS[uid]["name"] if uid in MOCK_USERS else "Customer"
    complaint_id = _gen_ticket_id("CMP", rng=rng)
    return {
        "success": True,
        "message": (
            f"Complaint #{complaint_id} logged for {user_label}. "
            f"Summary: '{clean_complaint[:100]}'. {POLICIES['complaint_sla']}."
        ),
        "complaint_id": complaint_id,
    }


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    orders: dict[str, dict[str, Any]],
    fallback_query: str = "",
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Dispatch a tool call safely on the provided isolated `orders` dict."""
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "check_order_status":
        return check_order_status(args.get("order_id"), orders)
    if tool_name == "process_refund":
        return process_refund(
            args.get("order_id"),
            orders,
            reason=args.get("reason") or "Customer request",
            rng=rng,
        )
    if tool_name == "cancel_order":
        return cancel_order(args.get("order_id"), orders, rng=rng)
    if tool_name == "check_payment":
        return check_payment(args.get("user_id"))
    if tool_name == "escalate_to_human":
        return escalate_to_human(args.get("issue") or fallback_query, rng=rng)
    if tool_name == "log_complaint":
        return log_complaint(
            complaint=args.get("complaint") or fallback_query,
            user_id=args.get("user_id"),
            rng=rng,
        )
    return {
        "success": False,
        "error": "unknown_tool",
        "message": f"Unknown tool '{tool_name}'.",
    }
