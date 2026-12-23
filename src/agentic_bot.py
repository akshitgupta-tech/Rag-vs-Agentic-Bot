"""Two-pass tool-calling Agentic customer-support bot.

Pipeline:
1. Pass 1 plans and emits tool calls via native function calling (with a JSON
   planner fallback if the backend rejects malformed tool syntax).
2. Requested tools execute locally on an isolated copy of MOCK_ORDERS_ORIGINAL.
3. Pass 2 receives actual tool outputs and synthesizes a grounded customer reply.
"""

from __future__ import annotations

import copy
import json
import random
import time
from typing import Any

from src.config import (
    BOT_MAX_TOKENS,
    BOT_MODEL,
    BOT_TEMPERATURE,
    INTENT_TO_TOOL,
    MOCK_ORDERS_ORIGINAL,
    POLICIES_TEXT,
    RANDOM_SEED,
)
from src.llm import LLMCallError, LLMClient, LLMResponse
from src.tool_schemas import TOOL_SCHEMAS
from src.tools import execute_tool

TOOL_TO_INTENT: dict[str, str] = {tool: intent for intent, tool in INTENT_TO_TOOL.items()}
VALID_TOOL_NAMES: set[str] = set(TOOL_TO_INTENT.keys())


def _safe_parse_json_args(raw_args: Any) -> dict[str, Any]:
    """Parse tool-call JSON arguments safely into a dictionary."""
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _is_tool_use_failed(error: Exception) -> bool:
    """Detect Groq 400 tool_use_failed responses to trigger the JSON planner fallback."""
    cause = getattr(error, "__cause__", None) or error
    msg = f"{error} {cause}".lower()
    return "tool_use_failed" in msg or "failed to call a function" in msg


class AgenticBot:
    """Two-pass Plan -> Tool Execute -> Grounded Synthesis customer-support agent."""

    def __init__(
        self,
        llm_client: LLMClient,
        model: str = BOT_MODEL,
        temperature: float = BOT_TEMPERATURE,
        max_tokens: int = BOT_MAX_TOKENS,
        random_seed: int | None = RANDOM_SEED,
    ) -> None:
        self.llm = llm_client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._rng = random.Random(random_seed) if random_seed is not None else None

    def _system_prompt(self) -> str:
        return (
            "You are a customer support agent with access to backend support tools.\n\n"
            f"Company Policies:\n{POLICIES_TEXT}\n\n"
            "Rules:\n"
            "1. Call EVERY tool needed to address ALL parts of the customer's query. "
            "If the customer asks for two or more distinct actions, emit multiple tool calls.\n"
            "2. ONLY pass an order_id or user_id if the customer EXPLICITLY mentioned it in their "
            "query. NEVER guess or invent an ID like ORD001 or USR001.\n"
            "3. When replying after tool execution, ground your answer strictly in the exact "
            "tool outputs (order status, item name, ETA, refund amount, reference/ticket IDs, "
            "or missing-ID instructions) and company policies above. Never contradict a tool output."
        )

    def _plan_via_json_fallback(self, user_query: str) -> tuple[list[dict[str, Any]], LLMResponse]:
        """Fallback Pass 1 planner returning structured JSON tool calls."""
        tool_list = ", ".join(sorted(VALID_TOOL_NAMES))
        planner_prompt = (
            f"Plan which backend tools to call for this customer query.\n"
            f"Available tools: {tool_list}\n"
            "Tool arguments:\n"
            '- check_order_status: {"order_id": "..." or null}\n'
            '- process_refund: {"order_id": "..." or null, "reason": "..."}\n'
            '- cancel_order: {"order_id": "..." or null}\n'
            '- check_payment: {"user_id": "..." or null}\n'
            '- escalate_to_human: {"issue": "..."}\n'
            '- log_complaint: {"complaint": "...", "user_id": "..." or null}\n\n'
            "Rules:\n"
            "- Include a separate tool call for EACH distinct action requested.\n"
            "- NEVER invent an order_id or user_id that is not explicitly in the query.\n"
            'Return ONLY valid JSON: {"tool_calls": [{"name": "...", "arguments": {...}}]}\n\n'
            f"Customer Query: {user_query}"
        )
        resp = self.llm.complete(
            prompt=planner_prompt,
            system_prompt="You are a precise tool-routing planner. Output only JSON.",
            model=self.model,
            max_tokens=300,
            temperature=0.0,
        )
        cleaned = resp.content.replace("```json", "").replace("```", "").strip()
        planned_calls: list[dict[str, Any]] = []
        try:
            data = json.loads(cleaned)
            raw_calls = data.get("tool_calls", []) if isinstance(data, dict) else []
            for idx, item in enumerate(raw_calls):
                if isinstance(item, dict) and item.get("name") in VALID_TOOL_NAMES:
                    planned_calls.append(
                        {
                            "id": f"fallback_call_{idx + 1}",
                            "name": item["name"],
                            "arguments": item.get("arguments", {}),
                        }
                    )
        except json.JSONDecodeError:
            planned_calls = []
        return planned_calls, resp

    def query(self, user_query: str) -> dict[str, Any]:
        """Execute Pass 1 (plan/tool select) -> Execute tools -> Pass 2 (grounded synthesis)."""
        system_msg = {"role": "system", "content": self._system_prompt()}
        user_msg = {"role": "user", "content": user_query}

        total_llm_latency = 0.0
        total_rate_wait = 0.0
        llm_calls = 0
        used_fallback_planner = False

        # Pass 1: Plan & select tools
        try:
            pass1 = self.llm.chat(
                messages=[system_msg, user_msg],
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
            )
            llm_calls += 1
            total_llm_latency += pass1.api_latency_seconds
            total_rate_wait += pass1.rate_limit_wait_seconds
            requested_calls = pass1.tool_calls
        except LLMCallError as exc:
            if not _is_tool_use_failed(exc):
                raise
            used_fallback_planner = True
            requested_calls, pass1 = self._plan_via_json_fallback(user_query)
            llm_calls += 1
            total_llm_latency += pass1.api_latency_seconds
            total_rate_wait += pass1.rate_limit_wait_seconds

        # Execute requested tools on an isolated copy of mock orders
        local_orders = copy.deepcopy(MOCK_ORDERS_ORIGINAL)
        tools_called: list[str] = []
        tool_outputs: list[str] = []
        tool_records: list[dict[str, Any]] = []
        all_success = True

        t_tools_start = time.perf_counter()
        for tc in requested_calls:
            tool_name = tc["name"]
            args = _safe_parse_json_args(tc.get("arguments"))
            result = execute_tool(
                tool_name=tool_name,
                arguments=args,
                orders=local_orders,
                fallback_query=user_query,
                rng=self._rng,
            )
            tools_called.append(tool_name)
            tool_outputs.append(result["message"])
            tool_records.append(
                {
                    "id": tc.get("id", f"call_{len(tool_records) + 1}"),
                    "name": tool_name,
                    "arguments": args,
                    "result": result,
                }
            )
            if not result.get("success", False):
                all_success = False
        tool_latency = round(time.perf_counter() - t_tools_start, 4)

        # Pass 2: Synthesize final customer reply strictly grounded in tool outputs
        if tool_records:
            if not used_fallback_planner:
                assistant_tool_msg = {
                    "role": "assistant",
                    "content": pass1.content or "",
                    "tool_calls": [
                        {
                            "id": rec["id"],
                            "type": "function",
                            "function": {
                                "name": rec["name"],
                                "arguments": json.dumps(rec["arguments"]),
                            },
                        }
                        for rec in tool_records
                    ],
                }
                tool_msgs = [
                    {
                        "role": "tool",
                        "tool_call_id": rec["id"],
                        "name": rec["name"],
                        "content": json.dumps(rec["result"]),
                    }
                    for rec in tool_records
                ]
                synthesis_messages = [system_msg, user_msg, assistant_tool_msg, *tool_msgs]
            else:
                observations = "\n".join(
                    f"- {rec['name']}({json.dumps(rec['arguments'])}) -> {rec['result']['message']}"
                    for rec in tool_records
                )
                synthesis_messages = [
                    system_msg,
                    {
                        "role": "user",
                        "content": (
                            f"Customer Query: {user_query}\n\n"
                            f"Tool Execution Results:\n{observations}\n\n"
                            "Write a clear, helpful customer support response grounded strictly "
                            "in the tool execution results and company policies above. Include "
                            "exact statuses, amounts, and reference/ticket IDs returned by the tools."
                        ),
                    },
                ]

            pass2 = self.llm.chat(
                messages=synthesis_messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            llm_calls += 1
            total_llm_latency += pass2.api_latency_seconds
            total_rate_wait += pass2.rate_limit_wait_seconds
            bot_response = pass2.content
        else:
            all_success = False
            if not used_fallback_planner and pass1.content:
                bot_response = pass1.content
            else:
                pass2 = self.llm.chat(
                    messages=[system_msg, user_msg],
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                llm_calls += 1
                total_llm_latency += pass2.api_latency_seconds
                total_rate_wait += pass2.rate_limit_wait_seconds
                bot_response = pass2.content

        sub_intents: list[str] = []
        for tname in tools_called:
            mapped = TOOL_TO_INTENT.get(tname)
            if mapped and mapped not in sub_intents:
                sub_intents.append(mapped)

        if len(sub_intents) > 1:
            intent_detected = "multi_step"
        elif len(sub_intents) == 1:
            intent_detected = sub_intents[0]
        else:
            intent_detected = "none"

        total_latency = round(total_llm_latency + tool_latency, 4)

        reasoning_trace = json.dumps(
            {
                "classified_intent": intent_detected,
                "sub_intents": sub_intents,
                "tools_executed": tools_called,
                "tool_calls": [
                    {
                        "name": rec["name"],
                        "arguments": rec["arguments"],
                        "success": rec["result"].get("success", False),
                    }
                    for rec in tool_records
                ],
                "tool_outputs": tool_outputs,
                "used_fallback_planner": used_fallback_planner,
            }
        )

        return {
            "bot_response": bot_response,
            "latency_seconds": total_latency,
            "llm_latency_seconds": round(total_llm_latency, 4),
            "tool_latency_seconds": tool_latency,
            "rate_limit_wait_seconds": round(total_rate_wait, 4),
            "llm_calls": llm_calls,
            "tools_called": "|".join(tools_called),
            "intent_detected": intent_detected,
            "sub_intents": "|".join(sub_intents),
            "tool_success": all_success,
            "reasoning_trace": reasoning_trace,
        }
