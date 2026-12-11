"""
Four Prompting & Routing Strategies for Multi-Step MCP Tool Orchestration:
1. direct_zeroshot: Single-turn tool call without CoT or schema-repair loop
2. react_cot: Thought -> Action -> Observation iterative loop
3. schema_guided_retry: Pre-execution JSON schema validation + structured repair feedback
4. planner_executor_router: Hierarchical task decomposition + category-scoped tool routing
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backends import ModelBackend
from mcp_env import TOOL_SPECS, MCPEnvironment, validate_tool_args


@dataclass
class EpisodeTrace:
    strategy: str
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0
    schema_violations: int = 0
    faults_recovered: int = 0
    faults_encountered: int = 0
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    submitted: Optional[Dict[str, Any]] = None


def extract_tool_call(raw: str) -> Optional[Dict[str, Any]]:
    """Parse JSON tool invocation `{"tool": ..., "arguments": {...}}` from model text."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if isinstance(obj, dict) and "tool" in obj and "arguments" in obj:
        return obj
    return None


def _render_tool_catalog(allowed_names: Optional[List[str]] = None) -> str:
    specs = [
        spec.to_prompt_dict()
        for name, spec in TOOL_SPECS.items()
        if allowed_names is None or name in allowed_names
    ]
    return json.dumps(specs, indent=2)


class BaseStrategy:
    name: str = "base"

    def run(self, task: dict, env: MCPEnvironment, backend: ModelBackend, max_turns: int = 8) -> EpisodeTrace:
        raise NotImplementedError


class DirectZeroShotStrategy(BaseStrategy):
    """Single-step/minimal-loop baseline with no CoT and no schema self-repair."""

    name = "direct_zeroshot"

    def run(self, task: dict, env: MCPEnvironment, backend: ModelBackend, max_turns: int = 8) -> EpisodeTrace:
        trace = EpisodeTrace(strategy=self.name)
        system = (
            "You are an MCP tool-calling agent. Reply ONLY with JSON: "
            '{"tool": "<name>", "arguments": {...}}. Available tools:\n'
            + _render_tool_catalog()
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task["goal"]},
        ]
        for _ in range(max_turns):
            resp = backend.chat(messages)
            trace.turns += 1
            trace.prompt_tokens += resp.prompt_tokens
            trace.completion_tokens += resp.completion_tokens
            trace.total_latency_ms += resp.latency_ms

            call = extract_tool_call(resp.content)
            if not call:
                trace.schema_violations += 1
                break
            res = env.call_tool(call["tool"], call["arguments"])
            trace.tool_calls.append({"tool": call["tool"], "args": call["arguments"], "result": res})
            if not res.get("ok"):
                if res.get("error_type") == "schema_error":
                    trace.schema_violations += 1
                if res.get("error_type") == "transient_fault":
                    trace.faults_encountered += 1
                break
            if env.submitted_result is not None:
                trace.submitted = env.submitted_result
                break
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": f"Tool result: {json.dumps(res)}"})
        return trace


class ReActCoTStrategy(BaseStrategy):
    """Thought-Action-Observation prompting that continues on errors up to max_turns."""

    name = "react_cot"

    def run(self, task: dict, env: MCPEnvironment, backend: ModelBackend, max_turns: int = 8) -> EpisodeTrace:
        trace = EpisodeTrace(strategy=self.name)
        system = (
            "Think step-by-step, then emit ONE JSON tool call on the final lines as "
            '{"tool": "<name>", "arguments": {...}}. Call `submit_task_result` when done.\n'
            f"Tools:\n{_render_tool_catalog()}"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task["goal"]},
        ]
        saw_fault = False
        for _ in range(max_turns):
            resp = backend.chat(messages)
            trace.turns += 1
            trace.prompt_tokens += resp.prompt_tokens
            trace.completion_tokens += resp.completion_tokens
            trace.total_latency_ms += resp.latency_ms

            call = extract_tool_call(resp.content)
            if not call:
                trace.schema_violations += 1
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": 'Invalid format. Emit {"tool": ..., "arguments": {...}}.'})
                continue

            res = env.call_tool(call["tool"], call["arguments"])
            trace.tool_calls.append({"tool": call["tool"], "args": call["arguments"], "result": res})
            if not res.get("ok"):
                if res.get("error_type") == "schema_error":
                    trace.schema_violations += 1
                elif res.get("error_type") == "transient_fault":
                    trace.faults_encountered += 1
                    saw_fault = True
            elif saw_fault:
                trace.faults_recovered += 1
                saw_fault = False

            if env.submitted_result is not None:
                trace.submitted = env.submitted_result
                break
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": f"Observation: {json.dumps(res)}"})
        return trace


class SchemaGuidedRetryStrategy(BaseStrategy):
    """
    Pre-validates tool JSON against MCP inputSchema before environment dispatch,
    injecting exact schema-violation diagnostics for targeted self-repair.
    """

    name = "schema_guided_retry"

    def run(self, task: dict, env: MCPEnvironment, backend: ModelBackend, max_turns: int = 8) -> EpisodeTrace:
        trace = EpisodeTrace(strategy=self.name)
        system = (
            "You are a schema-strict MCP agent. Emit ONLY valid JSON: "
            '{"tool": "<name>", "arguments": {...}}. Match types and enums exactly.\n'
            f"Tools:\n{_render_tool_catalog()}"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task["goal"]},
        ]
        saw_fault_tool: Optional[str] = None
        for _ in range(max_turns):
            resp = backend.chat(messages)
            trace.turns += 1
            trace.prompt_tokens += resp.prompt_tokens
            trace.completion_tokens += resp.completion_tokens
            trace.total_latency_ms += resp.latency_ms

            call = extract_tool_call(resp.content)
            if not call or call.get("tool") not in TOOL_SPECS:
                trace.schema_violations += 1
                messages.append({"role": "assistant", "content": resp.content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"ValidatorError: unknown tool or invalid JSON. Allowed tools: {list(TOOL_SPECS.keys())}",
                    }
                )
                continue

            spec = TOOL_SPECS[call["tool"]]
            ok_schema, schema_err = validate_tool_args(spec, call["arguments"])
            if not ok_schema:
                trace.schema_violations += 1
                messages.append({"role": "assistant", "content": resp.content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"PreFlight {schema_err} Expected schema: {json.dumps(spec.to_prompt_dict()['inputSchema'])}",
                    }
                )
                continue

            res = env.call_tool(call["tool"], call["arguments"])
            trace.tool_calls.append({"tool": call["tool"], "args": call["arguments"], "result": res})
            if not res.get("ok"):
                if res.get("error_type") == "transient_fault":
                    trace.faults_encountered += 1
                    saw_fault_tool = call["tool"]
            elif saw_fault_tool == call["tool"]:
                trace.faults_recovered += 1
                saw_fault_tool = None

            if env.submitted_result is not None:
                trace.submitted = env.submitted_result
                break
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": f"ToolResult: {json.dumps(res)}"})
        return trace


class PlannerExecutorRouterStrategy(BaseStrategy):
    """
    Two-stage Planner + Category-Scoped Executor:
    1. Planner predicts required tool categories (`discovery`, `document`, `editing`, `compliance`, `export`, `analytics`).
    2. Executor receives only the routed tool subset (+ `submit_task_result`), cutting schema distraction.
    """

    name = "planner_executor_router"

    CATEGORY_KEYWORDS = {
        "discovery": ["search", "find", "tag", "metadata", "xmp"],
        "document": ["invoice", "pdf", "document", "report", "extract", "line item"],
        "editing": ["layer", "opacity", "blur", "recolor", "hide", "psd"],
        "compliance": ["brand", "compliance", "palette"],
        "export": ["export", "dpi", "png", "webp"],
        "analytics": ["total", "tax", "budget", "subtotal", "sum"],
    }

    def route_tools(self, goal: str, backend: Optional[ModelBackend] = None) -> List[str]:
        goal_l = goal.lower()
        selected_cats = {
            cat
            for cat, kws in self.CATEGORY_KEYWORDS.items()
            if any(kw in goal_l for kw in kws)
        }
        if not selected_cats:
            selected_cats = set(self.CATEGORY_KEYWORDS.keys())
        routed = [
            name
            for name, spec in TOOL_SPECS.items()
            if spec.category in selected_cats or spec.category == "completion"
        ]
        return routed

    def run(self, task: dict, env: MCPEnvironment, backend: ModelBackend, max_turns: int = 8) -> EpisodeTrace:
        trace = EpisodeTrace(strategy=self.name)
        routed_tools = self.route_tools(task["goal"], backend=backend)

        # Step 1: Compact planning call
        plan_resp = backend.chat(
            [
                {
                    "role": "system",
                    "content": f"Create a concise 2-4 step execution plan using tools: {routed_tools}.",
                },
                {"role": "user", "content": task["goal"]},
            ]
        )
        trace.turns += 1
        trace.prompt_tokens += plan_resp.prompt_tokens
        trace.completion_tokens += plan_resp.completion_tokens
        trace.total_latency_ms += plan_resp.latency_ms

        system = (
            "Execute the plan step-by-step. Reply ONLY with JSON "
            '{"tool": "<name>", "arguments": {...}}. Retry if TransientError occurs.\n'
            f"Plan:\n{plan_resp.content}\n\nScoped Tools:\n{_render_tool_catalog(routed_tools)}"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task["goal"]},
        ]
        saw_fault_tool: Optional[str] = None
        for _ in range(max_turns - 1):
            resp = backend.chat(messages)
            trace.turns += 1
            trace.prompt_tokens += resp.prompt_tokens
            trace.completion_tokens += resp.completion_tokens
            trace.total_latency_ms += resp.latency_ms

            call = extract_tool_call(resp.content)
            if not call or call.get("tool") not in TOOL_SPECS:
                trace.schema_violations += 1
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": f"Use one of {routed_tools}."})
                continue

            spec = TOOL_SPECS[call["tool"]]
            ok_schema, schema_err = validate_tool_args(spec, call["arguments"])
            if not ok_schema:
                trace.schema_violations += 1
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": f"Fix {schema_err}"})
                continue

            res = env.call_tool(call["tool"], call["arguments"])
            trace.tool_calls.append({"tool": call["tool"], "args": call["arguments"], "result": res})
            if not res.get("ok"):
                if res.get("error_type") == "transient_fault":
                    trace.faults_encountered += 1
                    saw_fault_tool = call["tool"]
            elif saw_fault_tool == call["tool"]:
                trace.faults_recovered += 1
                saw_fault_tool = None

            if env.submitted_result is not None:
                trace.submitted = env.submitted_result
                break
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": f"Observation: {json.dumps(res)}"})
        return trace


STRATEGIES: Dict[str, BaseStrategy] = {
    "direct_zeroshot": DirectZeroShotStrategy(),
    "react_cot": ReActCoTStrategy(),
    "schema_guided_retry": SchemaGuidedRetryStrategy(),
    "planner_executor_router": PlannerExecutorRouterStrategy(),
}
