"""
Generates 60 structured multi-step MCP evaluation tasks across 3 difficulty tiers:
- Tier 1 (20 tasks): Single-tool lookup/inspection
- Tier 2 (20 tasks): Multi-step cross-tool orchestration
- Tier 3 (20 tasks): Multi-step orchestration with transient fault injection (429/409)
"""

from __future__ import annotations

import json
from pathlib import Path


def build_tasks() -> list[dict]:
    tasks: list[dict] = []

    # Tier 1: Single-tool precision + submission
    t1_templates = [
        ("Find all PDF assets matching 'invoice' and submit the asset_id.", ["search_assets", "submit_task_result"], "doc_q4_invoice"),
        ("Inspect PDF 'doc_q4_invoice' with tables enabled and submit its summary.", ["inspect_document", "submit_task_result"], "enterprise"),
        ("Inspect PDF 'doc_brand_report' and submit its line items.", ["inspect_document", "submit_task_result"], "800"),
        ("Check if 'psd_hero_banner' complies with palette 'adobe_red_2026' and submit.", ["validate_brand_compliance", "submit_task_result"], "true"),
        ("Export 'psd_product_shot' as webp at 300 dpi and submit the export_id.", ["export_asset", "submit_task_result"], "300dpi"),
    ]
    for i in range(20):
        goal, exp_tools, ans_sub = t1_templates[i % len(t1_templates)]
        tasks.append(
            {
                "id": f"mcp_t1_{i + 1:02d}",
                "tier": "tier1_single_tool",
                "goal": goal,
                "expected_tools": exp_tools,
                "expected_answer_contains": ans_sub,
                "fault_plan": {},
            }
        )

    # Tier 2: Multi-step orchestration
    t2_templates = [
        (
            "Inspect 'doc_q4_invoice' to get line_items, compute the budget summary with 0.08 tax_rate, and submit the total.",
            ["inspect_document", "compute_budget_summary", "submit_task_result"],
            "2160",
        ),
        (
            "Set 'psd_hero_banner' layer 'logo' to hide with value 'true', validate against 'adobe_red_2026', export as png at 300 dpi, and submit.",
            ["apply_layer_edit", "validate_brand_compliance", "export_asset", "submit_task_result"],
            "psd_hero_banner_300dpi.png",
        ),
        (
            "Search for 'banner' PSD assets, tag 'psd_hero_banner' with XMP key 'campaign' value 'summit26', and submit.",
            ["search_assets", "update_metadata_tag", "submit_task_result"],
            "summit26",
        ),
        (
            "Inspect 'doc_brand_report', compute its total with 0.10 tax_rate, and submit the grand total.",
            ["inspect_document", "compute_budget_summary", "submit_task_result"],
            "1100",
        ),
    ]
    for i in range(20):
        goal, exp_tools, ans_sub = t2_templates[i % len(t2_templates)]
        tasks.append(
            {
                "id": f"mcp_t2_{i + 1:02d}",
                "tier": "tier2_multi_step",
                "goal": goal,
                "expected_tools": exp_tools,
                "expected_answer_contains": ans_sub,
                "fault_plan": {},
            }
        )

    # Tier 3: Multi-step + transient fault injection (rate_limit / stale_lock)
    t3_templates = [
        (
            "Inspect 'doc_q4_invoice', compute total with 0.08 tax_rate, and submit.",
            ["inspect_document", "compute_budget_summary", "submit_task_result"],
            "2160",
            {"compute_budget_summary": "rate_limit"},
        ),
        (
            "Modify 'psd_product_shot' layer 'shadow' with operation 'opacity' and value '0.5', then export as png at 150 dpi and submit.",
            ["apply_layer_edit", "export_asset", "submit_task_result"],
            "150dpi",
            {"export_asset": "stale_lock"},
        ),
        (
            "Validate 'psd_product_shot' against 'warm_editorial', attach tag 'status'='approved', and submit.",
            ["validate_brand_compliance", "update_metadata_tag", "submit_task_result"],
            "approved",
            {"update_metadata_tag": "rate_limit"},
        ),
        (
            "Search 'report' PDFs, inspect 'doc_brand_report', and submit its summary.",
            ["search_assets", "inspect_document", "submit_task_result"],
            "brochures",
            {"inspect_document": "rate_limit"},
        ),
    ]
    for i in range(20):
        goal, exp_tools, ans_sub, fault = t3_templates[i % len(t3_templates)]
        tasks.append(
            {
                "id": f"mcp_t3_{i + 1:02d}",
                "tier": "tier3_fault_recovery",
                "goal": goal,
                "expected_tools": exp_tools,
                "expected_answer_contains": ans_sub,
                "fault_plan": fault,
            }
        )
    return tasks


def main() -> None:
    out = Path(__file__).resolve().parent / "tasks_60.jsonl"
    tasks = build_tasks()
    out.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    print(f"Wrote {len(tasks)} MCP benchmark tasks to {out}")


if __name__ == "__main__":
    main()
