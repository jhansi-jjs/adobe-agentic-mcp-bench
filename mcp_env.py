"""
Self-contained Model Context Protocol (MCP) Tool Server & Fault-Injection Environment.

Simulates an Adobe-style Document & Creative Asset Workflow MCP server with strict
JSON-schema argument validation, stateful asset mutations, and reproducible fault injection.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class ToolSpec:
    """MCP-style tool definition with strict JSON Schema parameters."""

    name: str
    category: str
    description: str
    parameters: Dict[str, Any]
    required: List[str]

    def to_prompt_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": self.parameters,
                "required": self.required,
                "additionalProperties": False,
            },
        }


def validate_tool_args(spec: ToolSpec, args: Any) -> Tuple[bool, Optional[str]]:
    """Validate tool call arguments against the MCP tool JSON schema."""
    if not isinstance(args, dict):
        return False, "SchemaError: arguments must be a JSON object."

    for req_key in spec.required:
        if req_key not in args or args[req_key] is None:
            return False, f"SchemaError: missing required field '{req_key}'."

    for key, val in args.items():
        if key not in spec.parameters:
            return False, f"SchemaError: unexpected property '{key}'."
        prop = spec.parameters[key]
        expected_type = prop.get("type")
        if expected_type == "string" and not isinstance(val, str):
            return False, f"SchemaError: '{key}' must be string, got {type(val).__name__}."
        if expected_type == "boolean" and not isinstance(val, bool):
            return False, f"SchemaError: '{key}' must be boolean, got {type(val).__name__}."
        if expected_type == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return False, f"SchemaError: '{key}' must be integer, got {type(val).__name__}."
        if expected_type == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            return False, f"SchemaError: '{key}' must be number, got {type(val).__name__}."
        if expected_type == "array":
            if not isinstance(val, list):
                return False, f"SchemaError: '{key}' must be array, got {type(val).__name__}."
            item_type = prop.get("items", {}).get("type")
            if item_type == "number" and not all(
                not isinstance(x, bool) and isinstance(x, (int, float)) for x in val
            ):
                return False, f"SchemaError: '{key}' elements must be numbers."
        if "enum" in prop and val not in prop["enum"]:
            return False, f"SchemaError: '{key}' value '{val}' not in enum {prop['enum']}."
        if "minimum" in prop and isinstance(val, (int, float)) and val < prop["minimum"]:
            return False, f"SchemaError: '{key}'={val} < minimum {prop['minimum']}."
        if "maximum" in prop and isinstance(val, (int, float)) and val > prop["maximum"]:
            return False, f"SchemaError: '{key}'={val} > maximum {prop['maximum']}."

    return True, None


TOOL_SPECS: Dict[str, ToolSpec] = {
    "search_assets": ToolSpec(
        name="search_assets",
        category="discovery",
        description="Search creative assets and PDFs by query and optional media_type.",
        parameters={
            "query": {"type": "string"},
            "media_type": {"type": "string", "enum": ["pdf", "psd", "image", "all"]},
        },
        required=["query"],
    ),
    "inspect_document": ToolSpec(
        name="inspect_document",
        category="document",
        description="Extract text summary and invoice/table numeric line items from a PDF asset.",
        parameters={
            "doc_id": {"type": "string"},
            "extract_tables": {"type": "boolean"},
        },
        required=["doc_id"],
    ),
    "apply_layer_edit": ToolSpec(
        name="apply_layer_edit",
        category="editing",
        description="Modify a named layer inside a PSD/image asset.",
        parameters={
            "asset_id": {"type": "string"},
            "layer_name": {"type": "string"},
            "operation": {"type": "string", "enum": ["opacity", "blur", "recolor", "hide"]},
            "value": {"type": "string"},
        },
        required=["asset_id", "layer_name", "operation", "value"],
    ),
    "validate_brand_compliance": ToolSpec(
        name="validate_brand_compliance",
        category="compliance",
        description="Verify asset colors and fonts against a corporate palette ID.",
        parameters={
            "asset_id": {"type": "string"},
            "palette_id": {"type": "string", "enum": ["adobe_red_2026", "enterprise_slate", "warm_editorial"]},
        },
        required=["asset_id", "palette_id"],
    ),
    "export_asset": ToolSpec(
        name="export_asset",
        category="export",
        description="Render and export an asset to PNG, PDF, or WEBP at a target DPI.",
        parameters={
            "asset_id": {"type": "string"},
            "format": {"type": "string", "enum": ["png", "pdf", "webp"]},
            "dpi": {"type": "integer", "minimum": 72, "maximum": 600},
        },
        required=["asset_id", "format", "dpi"],
    ),
    "compute_budget_summary": ToolSpec(
        name="compute_budget_summary",
        category="analytics",
        description="Compute subtotal, tax, and grand total from numeric line items.",
        parameters={
            "values": {"type": "array", "items": {"type": "number"}},
            "tax_rate": {"type": "number", "minimum": 0.0, "maximum": 0.5},
        },
        required=["values", "tax_rate"],
    ),
    "update_metadata_tag": ToolSpec(
        name="update_metadata_tag",
        category="discovery",
        description="Attach or update an XMP metadata tag on an asset.",
        parameters={
            "asset_id": {"type": "string"},
            "key": {"type": "string"},
            "value": {"type": "string"},
        },
        required=["asset_id", "key", "value"],
    ),
    "submit_task_result": ToolSpec(
        name="submit_task_result",
        category="completion",
        description="Finalize the workflow and submit verified output artifact IDs and answer.",
        parameters={
            "status": {"type": "string", "enum": ["success", "blocked"]},
            "answer": {"type": "string"},
            "artifact_ids": {"type": "array", "items": {"type": "string"}},
        },
        required=["status", "answer"],
    ),
}


DEFAULT_ASSETS: Dict[str, Dict[str, Any]] = {
    "doc_q4_invoice": {
        "media_type": "pdf",
        "title": "Q4 Creative Cloud Enterprise Invoice",
        "tags": ["finance", "q4", "invoice"],
        "line_items": [1200.0, 450.0, 350.0],
        "summary": "Enterprise seats and PDF Services API usage for Q4.",
    },
    "doc_brand_report": {
        "media_type": "pdf",
        "title": "2026 Annual Brand Design Audit",
        "tags": ["brand", "audit", "report"],
        "line_items": [800.0, 200.0],
        "summary": "Typography and color contrast evaluation across 14 regional brochures.",
    },
    "psd_hero_banner": {
        "media_type": "psd",
        "title": "Summit Hero Banner Layered Composition",
        "tags": ["hero", "banner", "campaign"],
        "layers": {"background": "slate", "logo": "visible", "headline": "Adobe Summit 2026"},
        "palette": "adobe_red_2026",
    },
    "psd_product_shot": {
        "media_type": "psd",
        "title": "Studio Product Key Visual",
        "tags": ["product", "studio", "campaign"],
        "layers": {"shadow": "opacity:0.8", "bottle": "visible", "badge": "visible"},
        "palette": "warm_editorial",
    },
}


class MCPEnvironment:
    """Stateful MCP execution sandbox with fault injection and call telemetry."""

    def __init__(self, fault_plan: Optional[Dict[str, str]] = None) -> None:
        self.assets = copy.deepcopy(DEFAULT_ASSETS)
        self.fault_plan = dict(fault_plan or {})
        self.faults_triggered: Dict[str, int] = {}
        self.call_log: List[Dict[str, Any]] = []
        self.exports: List[Dict[str, Any]] = []
        self.submitted_result: Optional[Dict[str, Any]] = None

    def call_tool(self, name: str, arguments: Any) -> Dict[str, Any]:
        """Validate schema, inject configured faults once, and execute tool."""
        if name not in TOOL_SPECS:
            err = f"UnknownToolError: tool '{name}' does not exist."
            self.call_log.append({"tool": name, "args": arguments, "ok": False, "error_type": "unknown_tool"})
            return {"ok": False, "error": err, "error_type": "unknown_tool"}

        spec = TOOL_SPECS[name]
        valid, schema_err = validate_tool_args(spec, arguments)
        if not valid:
            self.call_log.append({"tool": name, "args": arguments, "ok": False, "error_type": "schema_error"})
            return {"ok": False, "error": schema_err, "error_type": "schema_error"}

        # Fault injection: triggers once on the target tool, succeeding on retry.
        if name in self.fault_plan and self.faults_triggered.get(name, 0) == 0:
            self.faults_triggered[name] = 1
            fault_code = self.fault_plan[name]
            err_msg = {
                "rate_limit": f"TransientError(429): '{name}' rate-limited; retry the call.",
                "stale_lock": f"TransientError(409): asset lock busy during '{name}'; retry after backoff.",
            }.get(fault_code, f"TransientError: temporary failure in '{name}'; please retry.")
            self.call_log.append({"tool": name, "args": arguments, "ok": False, "error_type": "transient_fault"})
            return {"ok": False, "error": err_msg, "error_type": "transient_fault"}

        handler: Callable[[Dict[str, Any]], Dict[str, Any]] = getattr(self, f"_exec_{name}")
        result = handler(arguments)
        self.call_log.append(
            {
                "tool": name,
                "args": arguments,
                "ok": result.get("ok", True),
                "error_type": result.get("error_type"),
            }
        )
        return result

    def _exec_search_assets(self, args: Dict[str, Any]) -> Dict[str, Any]:
        q = args["query"].lower()
        mtype = args.get("media_type", "all")
        matches = []
        for aid, meta in self.assets.items():
            if mtype != "all" and meta["media_type"] != mtype:
                continue
            haystack = f"{aid} {meta['title']} {' '.join(meta['tags'])}".lower()
            if any(tok in haystack for tok in q.split()):
                matches.append({"asset_id": aid, "title": meta["title"], "media_type": meta["media_type"]})
        return {"ok": True, "matches": matches}

    def _exec_inspect_document(self, args: Dict[str, Any]) -> Dict[str, Any]:
        doc_id = args["doc_id"]
        if doc_id not in self.assets or self.assets[doc_id]["media_type"] != "pdf":
            return {"ok": False, "error": f"NotFoundError: PDF '{doc_id}' not found.", "error_type": "not_found"}
        doc = self.assets[doc_id]
        payload: Dict[str, Any] = {"ok": True, "doc_id": doc_id, "summary": doc["summary"]}
        if args.get("extract_tables", True):
            payload["line_items"] = doc["line_items"]
        return payload

    def _exec_apply_layer_edit(self, args: Dict[str, Any]) -> Dict[str, Any]:
        aid = args["asset_id"]
        if aid not in self.assets or "layers" not in self.assets[aid]:
            return {"ok": False, "error": f"NotFoundError: editable asset '{aid}' not found.", "error_type": "not_found"}
        layer = args["layer_name"]
        if layer not in self.assets[aid]["layers"]:
            return {
                "ok": False,
                "error": f"LayerNotFound: '{layer}' not in {list(self.assets[aid]['layers'].keys())}",
                "error_type": "invalid_layer",
            }
        self.assets[aid]["layers"][layer] = f"{args['operation']}:{args['value']}"
        return {"ok": True, "asset_id": aid, "updated_layers": self.assets[aid]["layers"]}

    def _exec_validate_brand_compliance(self, args: Dict[str, Any]) -> Dict[str, Any]:
        aid = args["asset_id"]
        if aid not in self.assets:
            return {"ok": False, "error": f"NotFoundError: asset '{aid}' not found.", "error_type": "not_found"}
        asset_palette = self.assets[aid].get("palette", "enterprise_slate")
        compliant = asset_palette == args["palette_id"]
        return {"ok": True, "asset_id": aid, "compliant": compliant, "detected_palette": asset_palette}

    def _exec_export_asset(self, args: Dict[str, Any]) -> Dict[str, Any]:
        aid = args["asset_id"]
        if aid not in self.assets:
            return {"ok": False, "error": f"NotFoundError: asset '{aid}' not found.", "error_type": "not_found"}
        export_id = f"{aid}_{args['dpi']}dpi.{args['format']}"
        record = {"export_id": export_id, "asset_id": aid, "format": args["format"], "dpi": args["dpi"]}
        self.exports.append(record)
        return {"ok": True, "export": record}

    def _exec_compute_budget_summary(self, args: Dict[str, Any]) -> Dict[str, Any]:
        subtotal = round(sum(float(v) for v in args["values"]), 2)
        tax = round(subtotal * float(args["tax_rate"]), 2)
        total = round(subtotal + tax, 2)
        return {"ok": True, "subtotal": subtotal, "tax": tax, "total": total}

    def _exec_update_metadata_tag(self, args: Dict[str, Any]) -> Dict[str, Any]:
        aid = args["asset_id"]
        if aid not in self.assets:
            return {"ok": False, "error": f"NotFoundError: asset '{aid}' not found.", "error_type": "not_found"}
        self.assets[aid].setdefault("xmp", {})[args["key"]] = args["value"]
        return {"ok": True, "asset_id": aid, "xmp": self.assets[aid]["xmp"]}

    def _exec_submit_task_result(self, args: Dict[str, Any]) -> Dict[str, Any]:
        self.submitted_result = {
            "status": args["status"],
            "answer": args["answer"],
            "artifact_ids": args.get("artifact_ids", []),
        }
        return {"ok": True, "submitted": self.submitted_result}
