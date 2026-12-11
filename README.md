# Agentic Tool-Use & Model Context Protocol (MCP) Benchmark

An empirical systems/NLP evaluation harness benchmarking how **small open-weights models (7B–8B via Ollama)** compare against frontier models across **multi-step MCP tool orchestration, strict JSON-schema validation, and transient fault recovery**.

---

## 1. Research Hypothesis & Architecture

1. **Schema-Guided Pre-Flight Repair (`schema_guided_retry`):** Small models frequently fail single-shot tool calls due to enum/type mismatches; pre-flight JSON-schema feedback repairs malformed calls without context bloat.
2. **Hierarchical Tool Scoping (`planner_executor_router`):** Routing tasks to a task-relevant tool category subset cuts schema distraction, lowers token overhead, and improves multi-step completion under `429`/`409` fault injection.

```text
adobe-agentic-mcp-bench/
├── mcp_env.py            # Stateful MCP server (8 Adobe-style tools), strict JSON-schema validator, fault injector
├── strategies.py         # 4 orchestration strategies: direct_zeroshot, react_cot, schema_guided_retry, planner_executor_router
├── backends.py           # Zero-dependency Ollama (localhost:11434) & OpenAI-compatible HTTP adapters
├── eval.py               # 60-task (3-tier) evaluator + automatic README benchmark updater
├── analyze_results.py    # Strategy comparison & token-efficiency chart generator
├── data/
│   ├── generate_tasks.py # Generates 60 multi-step & fault-injected tasks
│   └── tasks_60.jsonl    # 20 single-tool, 20 multi-step, 20 fault-recovery tasks
├── notebooks/
│   └── exploration.ipynb # Exploratory trace notebook (core modules stay at root)
├── tests/
│   └── test_mcp_bench.py # Unit tests for schema validation, fault recovery, and all 4 strategies
└── results/              # Benchmark JSON/CSV outputs and charts
```

---

## 2. Ablation & Benchmark Table

Run against your local Ollama model (`llama3:latest` or `qwen2.5:7b`) and optionally compare against a frontier model (`--provider openai --model gpt-4o-mini`):

```bash
python eval.py --provider ollama --model llama3:latest --update-readme
python analyze_results.py
```

<!-- MCP_BENCH_START -->
| Model | Strategy | Task Completion % (↑) | Tool Accuracy % (↑) | Schema Violation % (↓) | Fault Recovery % (↑) | Avg Turns | Avg Tokens | Latency ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ollama:llama3.2:3b` | `direct_zeroshot` | 0.0% | 26.1% | 45.7% | 0.0% | 1.35 | 1764 | 85016.3 |
| `ollama:llama3.2:3b` | `react_cot` | 0.0% | 24.4% | 88.1% | 100.0% | 6.13 | 12252 | 31235.3 |
| `ollama:llama3.2:3b` | `schema_guided_retry` | 0.0% | 62.8% | 65.9% | 100.0% | 5.72 | 10151 | 21552.3 |
| `ollama:llama3.2:3b` | `planner_executor_router` | 0.0% | 54.9% | 65.6% | 100.0% | 7.50 | 7680 | 26103.8 |
<!-- MCP_BENCH_END -->

---

## 3. Visual Artifacts & Error Analysis (`results/`)

Running `python analyze_results.py` generates:
- **Strategy Comparison Bar Chart:** `results/strategy_comparison.png`
- **Token Overhead vs. Task Completion Tradeoff:** `results/token_efficiency_curve.png`

### Failure-Mode Analysis Across Prompting Strategies
| Failure Pattern | Affected Strategy | Explanation |
|---|---|---|
| **1. Enum / Type Hallucination** | `direct_zeroshot` | Emits invalid formats (e.g., `"gif"` instead of `["png", "pdf", "webp"]`) and terminates without retry. |
| **2. Transient Fault Abandonment** | `direct_zeroshot` | Stops on injected `429 rate_limit` / `409 stale_lock` errors instead of retrying idempotent calls. |
| **3. Tool-Catalog Distraction** | `react_cot` | Small 7B–8B models occasionally pick `update_metadata_tag` instead of `apply_layer_edit` when all 8 schemas are in context. |

---

## 4. Running Unit Tests (Zero External Dependencies)

```bash
python -m unittest discover -s tests -v
```
