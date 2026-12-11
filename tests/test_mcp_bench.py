"""Unit tests for MCP schema validation, fault injection, and all 4 routing strategies."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from backends import ScriptedTestBackend
from eval import evaluate_task_success
from mcp_env import MCPEnvironment, TOOL_SPECS, validate_tool_args
from strategies import (
    DirectZeroShotStrategy,
    PlannerExecutorRouterStrategy,
    ReActCoTStrategy,
    SchemaGuidedRetryStrategy,
)


class TestMCPEnvironmentAndStrategies(unittest.TestCase):
    def test_schema_validation_rejects_bad_enum_and_bounds(self) -> None:
        ok, err = validate_tool_args(
            TOOL_SPECS["export_asset"],
            {"asset_id": "psd_hero_banner", "format": "gif", "dpi": 300},
        )
        self.assertFalse(ok)
        self.assertIn("enum", err or "")

        ok2, err2 = validate_tool_args(
            TOOL_SPECS["export_asset"],
            {"asset_id": "psd_hero_banner", "format": "png", "dpi": 30},
        )
        self.assertFalse(ok2)
        self.assertIn("minimum", err2 or "")

    def test_fault_injection_recovers_on_retry(self) -> None:
        env = MCPEnvironment(fault_plan={"compute_budget_summary": "rate_limit"})
        first = env.call_tool("compute_budget_summary", {"values": [100, 200], "tax_rate": 0.1})
        self.assertFalse(first["ok"])
        self.assertEqual(first["error_type"], "transient_fault")

        second = env.call_tool("compute_budget_summary", {"values": [100, 200], "tax_rate": 0.1})
        self.assertTrue(second["ok"])
        self.assertEqual(second["total"], 330.0)

    def test_direct_zeroshot_stops_on_schema_violation(self) -> None:
        backend = ScriptedTestBackend(
            [json.dumps({"tool": "export_asset", "arguments": {"asset_id": "psd_hero_banner", "format": "gif", "dpi": 300}})]
        )
        env = MCPEnvironment()
        trace = DirectZeroShotStrategy().run({"goal": "export banner"}, env, backend)
        self.assertEqual(trace.schema_violations, 1)
        self.assertIsNone(trace.submitted)

    def test_schema_guided_retry_recovers_schema_and_fault(self) -> None:
        backend = ScriptedTestBackend(
            [
                # Turn 1: invalid enum 'gif' -> caught by pre-flight schema validator
                json.dumps({"tool": "export_asset", "arguments": {"asset_id": "psd_hero_banner", "format": "gif", "dpi": 300}}),
                # Turn 2: valid schema -> hits injected transient fault
                json.dumps({"tool": "export_asset", "arguments": {"asset_id": "psd_hero_banner", "format": "png", "dpi": 300}}),
                # Turn 3: retry succeeds
                json.dumps({"tool": "export_asset", "arguments": {"asset_id": "psd_hero_banner", "format": "png", "dpi": 300}}),
                # Turn 4: submit result
                json.dumps({"tool": "submit_task_result", "arguments": {"status": "success", "answer": "psd_hero_banner_300dpi.png"}}),
            ]
        )
        env = MCPEnvironment(fault_plan={"export_asset": "stale_lock"})
        task = {
            "goal": "Export psd_hero_banner as png at 300 dpi",
            "expected_tools": ["export_asset", "submit_task_result"],
            "expected_answer_contains": "300dpi",
        }
        trace = SchemaGuidedRetryStrategy().run(task, env, backend, max_turns=6)
        self.assertEqual(trace.schema_violations, 1)
        self.assertEqual(trace.faults_encountered, 1)
        self.assertEqual(trace.faults_recovered, 1)
        scores = evaluate_task_success(task, trace)
        self.assertEqual(scores["completed"], 1.0)

    def test_planner_executor_router_scopes_tools(self) -> None:
        strat = PlannerExecutorRouterStrategy()
        routed = strat.route_tools("Inspect invoice PDF and compute budget total with tax")
        self.assertIn("inspect_document", routed)
        self.assertIn("compute_budget_summary", routed)
        self.assertNotIn("apply_layer_edit", routed)

        backend = ScriptedTestBackend(
            [
                "1. Inspect doc_q4_invoice. 2. Compute budget. 3. Submit.",
                json.dumps({"tool": "inspect_document", "arguments": {"doc_id": "doc_q4_invoice", "extract_tables": True}}),
                json.dumps({"tool": "compute_budget_summary", "arguments": {"values": [1200, 450, 350], "tax_rate": 0.08}}),
                json.dumps({"tool": "submit_task_result", "arguments": {"status": "success", "answer": "Total is 2160.0"}}),
            ]
        )
        env = MCPEnvironment()
        task = {
            "goal": "Inspect invoice doc_q4_invoice and compute budget total",
            "expected_tools": ["inspect_document", "compute_budget_summary", "submit_task_result"],
            "expected_answer_contains": "2160",
        }
        trace = strat.run(task, env, backend, max_turns=6)
        self.assertEqual(evaluate_task_success(task, trace)["completed"], 1.0)

    def test_react_cot_recovers_fault(self) -> None:
        backend = ScriptedTestBackend(
            [
                'Thought: compute sum.\n{"tool": "compute_budget_summary", "arguments": {"values": [10, 20], "tax_rate": 0.1}}',
                'Thought: retry after 429.\n{"tool": "compute_budget_summary", "arguments": {"values": [10, 20], "tax_rate": 0.1}}',
                'Thought: submit.\n{"tool": "submit_task_result", "arguments": {"status": "success", "answer": "33.0"}}',
            ]
        )
        env = MCPEnvironment(fault_plan={"compute_budget_summary": "rate_limit"})
        trace = ReActCoTStrategy().run({"goal": "sum"}, env, backend, max_turns=5)
        self.assertEqual(trace.faults_recovered, 1)
        self.assertIsNotNone(trace.submitted)

    def test_tasks_60_manifest_valid(self) -> None:
        p = Path(__file__).resolve().parents[1] / "data" / "tasks_60.jsonl"
        if p.exists():
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 60)


if __name__ == "__main__":
    unittest.main()
