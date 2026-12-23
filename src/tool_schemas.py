"""OpenAI/Groq-compatible JSON schemas for the customer-support backend tools."""

from __future__ import annotations

from typing import Any

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check_order_status",
            "description": "Check the current shipping status and ETA of a customer order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID explicitly mentioned by the customer (e.g., ORD001). Leave empty if not provided.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "process_refund",
            "description": "Initiate a monetary refund or reimbursement for a customer order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID explicitly mentioned by the customer. Leave empty if not provided.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short reason for the refund request.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "Cancel an existing customer order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID explicitly mentioned by the customer. Leave empty if not provided.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_payment",
            "description": "Check a user's saved payment method or provide payment troubleshooting and accepted payment methods.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "User ID explicitly mentioned by the customer (e.g., USR001). Leave empty if not provided.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate the conversation and create a support ticket to connect the customer with a human agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "issue": {
                        "type": "string",
                        "description": "Brief summary of the customer's issue.",
                    }
                },
                "required": ["issue"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_complaint",
            "description": "Log a formal customer complaint or claim against the service or business.",
            "parameters": {
                "type": "object",
                "properties": {
                    "complaint": {
                        "type": "string",
                        "description": "Brief summary of the complaint.",
                    },
                    "user_id": {
                        "type": "string",
                        "description": "User ID if explicitly mentioned by the customer.",
                    },
                },
                "required": ["complaint"],
            },
        },
    },
]
