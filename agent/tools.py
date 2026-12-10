"""Tool schemas exposed to the model, and the dispatcher onto CallSession."""
from __future__ import annotations

import json

from .session import CallSession, ToolError


def _tool(name: str, description: str, props: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
    }


S = {"type": "string"}
TOOLS = [
    _tool("verify_identity",
          "Record whether the person on the line confirmed they are the named retailer/owner. Call as soon as they confirm or deny. "
          "Purchase history and ordering are locked until this is true.",
          {"is_retailer": {"type": "boolean"}, "note": S}),
    _tool("get_retailer_insights",
          "Purchase history, items due for reorder with suggested quantities (already capped by stock), and one cross-sell idea. "
          "Only after identity is verified.", {}),
    _tool("search_products",
          "Find Marico SKUs by brand / product / pack words as the retailer said them (e.g. 'parachute small bottle'). "
          "Returns all matches with stock and price.", {"query": S}),
    _tool("check_stock", "Live distributor stock and price for one SKU, with an alternative if out of stock.", {"sku_id": S}),
    _tool("set_order_item",
          "Add a line or set its quantity to the given ABSOLUTE amount (use for changes too; 0 removes). "
          "unit is what the retailer said: 'piece', 'pack', 'litre', 'box', etc. Never convert boxes/cases yourself.",
          {"sku_id": S, "quantity": {"type": "number"}, "unit": S}),
    _tool("remove_order_item", "Remove a line from the order.", {"sku_id": S}),
    _tool("read_back_order",
          "Get the authoritative current order to read aloud. Must be called (and read out) after the last change and before confirm_order.", {}),
    _tool("confirm_order",
          "Finalise the order. Only after reading back the latest order AND the retailer explicitly said yes to it.",
          {"retailer_said": {"type": "string", "description": "The retailer's confirming words, verbatim."}}),
    _tool("schedule_callback",
          "Record a callback request (busy now, call later, wants a human).",
          {"when": {"type": "string", "description": "As stated, e.g. 'today after 5 PM'."}, "reason": S, "with_human": {"type": "boolean"}}),
    _tool("log_complaint",
          "Record a complaint (wrong/short/damaged delivery, billing, product quality).",
          {"description": S, "category": {"type": "string", "enum": ["wrong_quantity", "wrong_product", "damaged", "late_delivery", "billing", "quality", "other"]}}),
    _tool("escalate_to_human", "Hand over to a human sales rep: explicit request, angry retailer, or anything outside your remit.", {"reason": S}),
    _tool("set_do_not_call", "Retailer asked not to be called again.", {"reason": S}),
    _tool("log_market_insight", "Note useful market intelligence (competitor promotions, demand trends, local needs).", {"insight": S, "competitor": S}),
    _tool("note_language", "Call when the conversation language changes, e.g. Hindi -> English.", {"language": S}),
    _tool("end_call",
          "Call at the very end of the call after your goodbye line.",
          {"outcome": {"type": "string", "enum": ["ORDER_PLACED", "NO_ORDER", "CALLBACK_SCHEDULED", "ESCALATED", "DO_NOT_CALL", "WRONG_PERSON"]},
           "summary": {"type": "string", "description": "One-line summary for the sales team."}}),
]


def dispatch(session: CallSession, name: str, args: dict) -> tuple[str, bool]:
    """Run one tool. Returns (json_result, is_error)."""
    fn = {
        "verify_identity": lambda a: session.verify_identity(a["is_retailer"], a.get("note", "")),
        "get_retailer_insights": lambda a: session.get_retailer_insights(),
        "search_products": lambda a: session.search_products(a["query"]),
        "check_stock": lambda a: session.check_stock(a["sku_id"]),
        "set_order_item": lambda a: session.set_item(a["sku_id"], a["quantity"], a["unit"]),
        "remove_order_item": lambda a: session.remove_item(a["sku_id"]),
        "read_back_order": lambda a: session.read_back_order(),
        "confirm_order": lambda a: session.confirm_order(a["retailer_said"]),
        "schedule_callback": lambda a: session.schedule_callback(a["when"], a["reason"], a.get("with_human", False)),
        "log_complaint": lambda a: session.log_complaint(a["description"], a["category"]),
        "escalate_to_human": lambda a: session.escalate_to_human(a["reason"]),
        "set_do_not_call": lambda a: session.set_do_not_call(a["reason"]),
        "log_market_insight": lambda a: session.log_market_insight(a["insight"], a.get("competitor", "")),
        "note_language": lambda a: session.note_language(a["language"]),
        "end_call": lambda a: session.end_call(a["outcome"], a["summary"]),
    }.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool {name}"}), True
    try:
        return json.dumps(fn(args), ensure_ascii=False), False
    except ToolError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False), True
    except (KeyError, TypeError, ValueError) as e:
        return json.dumps({"error": f"Bad arguments for {name}: {e}"}), True
