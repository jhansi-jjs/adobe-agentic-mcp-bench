"""
Visual Analytics & Error Breakdown for the Agentic MCP Benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List


def generate_plots(summary: List[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    strategies = [r["strategy"] for r in summary]
    completion = [r["completion_pct"] for r in summary]
    recovery = [r["fault_recovery_pct"] for r in summary]
    tokens = [r["avg_tokens"] for r in summary]

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    x = range(len(strategies))
    w = 0.35
    ax.bar([i - w / 2 for i in x], completion, width=w, label="Task Completion %")
    ax.bar([i + w / 2 for i in x], recovery, width=w, label="Fault Recovery %")
    ax.set_xticks(list(x))
    ax.set_xticklabels(strategies, rotation=15)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Agentic MCP Benchmark: Completion & Fault Recovery by Strategy")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "strategy_comparison.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    ax.scatter(tokens, completion, s=110)
    for r in summary:
        ax.annotate(r["strategy"], (r["avg_tokens"], r["completion_pct"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Average Total Tokens / Task")
    ax.set_ylabel("Task Completion Rate (%)")
    ax.set_title("Token Overhead vs. Task Completion Tradeoff")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "token_efficiency_curve.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    summary_path = res_dir / "mcp_benchmark_summary.json"
    if not summary_path.exists():
        print(f"No {summary_path} found. Run eval.py first.")
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    generate_plots(summary, res_dir)
    print("Saved strategy_comparison.png and token_efficiency_curve.png")


if __name__ == "__main__":
    main()
