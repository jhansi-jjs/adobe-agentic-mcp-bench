"""
Evaluation Harness for Multi-Agent MCP Tool-Use Benchmark.

Evaluates 4 prompting/routing strategies across 60 multi-step tasks (3 tiers) and
reports Task Completion %, Tool-Call Accuracy %, Schema Violation %, Error Recovery %,
Average Turns, Total Tokens/Task, and Latency (ms).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

from backends import ModelBackend, OllamaBackend, OpenAICompatibleBackend
from mcp_env import MCPEnvironment
from strategies import STRATEGIES, EpisodeTrace


def evaluate_task_success(task: dict, trace: EpisodeTrace) -> Dict[str, float]:
    """Compute task completion and tool-call accuracy against ground-truth expectations."""
    expected_tools: List[str] = task["expected_tools"]
    called_ok_tools = [c["tool"] for c in trace.tool_calls if c["result"].get("ok")]

    matched_tools = sum(1 for t in expected_tools if t in called_ok_tools)
    tool_acc = matched_tools / max(1, len(expected_tools))

    submitted_ok = (
        trace.submitted is not None
        and trace.submitted.get("status") == "success"
        and all(t in called_ok_tools for t in expected_tools)
    )
    expected_substr = task.get("expected_answer_contains")
    if submitted_ok and expected_substr:
        ans = str(trace.submitted.get("answer", "")).lower()
        submitted_ok = str(expected_substr).lower() in ans

    return {
        "completed": 1.0 if submitted_ok else 0.0,
        "tool_accuracy": round(tool_acc, 4),
    }


def update_readme_table(readme_path: Path, summary_rows: List[dict]) -> None:
    if not readme_path.exists():
        return
    content = readme_path.read_text(encoding="utf-8")
    lines = [
        "| Model | Strategy | Task Completion % (↑) | Tool Accuracy % (↑) | Schema Violation % (↓) | Fault Recovery % (↑) | Avg Turns | Avg Tokens | Latency ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['model']}` | `{r['strategy']}` | {r['completion_pct']:.1f}% | "
            f"{r['tool_accuracy_pct']:.1f}% | {r['schema_violation_pct']:.1f}% | "
            f"{r['fault_recovery_pct']:.1f}% | {r['avg_turns']:.2f} | "
            f"{r['avg_tokens']:.0f} | {r['mean_latency_ms']:.1f} |"
        )
    table_md = "\n".join(lines)
    updated = re.sub(
        r"(<!-- MCP_BENCH_START -->).*?(<!-- MCP_BENCH_END -->)",
        f"\\1\n{table_md}\n\\2",
        content,
        flags=re.DOTALL,
    )
    readme_path.write_text(updated, encoding="utf-8")


def build_backend(args: argparse.Namespace) -> ModelBackend:
    if args.provider == "ollama":
        return OllamaBackend(model=args.model, base_url=args.base_url or "http://localhost:11434")
    if args.provider == "openai":
        return OpenAICompatibleBackend(model=args.model, base_url=args.base_url)
    raise ValueError(f"Unsupported provider: {args.provider}")


def run_benchmark(args: argparse.Namespace) -> None:
    tasks_path = Path(args.tasks)
    tasks = [json.loads(ln) for ln in tasks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit:
        tasks = tasks[: args.limit]

    backend = build_backend(args)
    strategy_names = args.strategies.split(",")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[dict] = []
    per_task_rows: List[dict] = []

    for sname in strategy_names:
        strategy = STRATEGIES[sname]
        completions, tool_accs, turns_list, tokens_list, lat_list = [], [], [], [], []
        total_calls = 0
        total_schema_viol = 0
        total_faults = 0
        total_recovered = 0

        for task in tasks:
            env = MCPEnvironment(fault_plan=task.get("fault_plan"))
            trace = strategy.run(task, env, backend, max_turns=args.max_turns)
            scores = evaluate_task_success(task, trace)

            completions.append(scores["completed"])
            tool_accs.append(scores["tool_accuracy"])
            turns_list.append(trace.turns)
            total_tok = trace.prompt_tokens + trace.completion_tokens
            tokens_list.append(total_tok)
            lat_list.append(trace.total_latency_ms)

            total_calls += max(1, len(trace.tool_calls) + trace.schema_violations)
            total_schema_viol += trace.schema_violations
            total_faults += trace.faults_encountered
            total_recovered += trace.faults_recovered

            per_task_rows.append(
                {
                    "task_id": task["id"],
                    "tier": task["tier"],
                    "model": backend.name,
                    "strategy": sname,
                    "completed": int(scores["completed"]),
                    "tool_accuracy": scores["tool_accuracy"],
                    "turns": trace.turns,
                    "schema_violations": trace.schema_violations,
                    "faults_encountered": trace.faults_encountered,
                    "faults_recovered": trace.faults_recovered,
                    "tokens": total_tok,
                    "latency_ms": round(trace.total_latency_ms, 2),
                }
            )

        n = len(tasks)
        summary_rows.append(
            {
                "model": backend.name,
                "strategy": sname,
                "num_tasks": n,
                "completion_pct": round(100.0 * sum(completions) / n, 2),
                "tool_accuracy_pct": round(100.0 * sum(tool_accs) / n, 2),
                "schema_violation_pct": round(100.0 * total_schema_viol / max(1, total_calls), 2),
                "fault_recovery_pct": round(100.0 * total_recovered / max(1, total_faults), 2)
                if total_faults > 0
                else 100.0,
                "avg_turns": round(sum(turns_list) / n, 2),
                "avg_tokens": round(sum(tokens_list) / n, 1),
                "mean_latency_ms": round(sum(lat_list) / n, 1),
            }
        )

    (out_dir / "mcp_benchmark_summary.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
    with (out_dir / "mcp_per_task.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_task_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_task_rows)

    if args.update_readme:
        update_readme_table(Path("README.md"), summary_rows)
    print(json.dumps(summary_rows, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate multi-step MCP tool-use strategies.")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "openai"])
    parser.add_argument("--model", default="llama3:latest")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--tasks", default="data/tasks_60.jsonl")
    parser.add_argument(
        "--strategies",
        default="direct_zeroshot,react_cot,schema_guided_retry,planner_executor_router",
    )
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--update-readme", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
