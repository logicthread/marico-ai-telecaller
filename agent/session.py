"""Call session: order state, validation rules and structured outputs.

Every rule that matters for the scored scenarios is enforced here, not in the prompt:
- no purchase history before the person on the line is verified as the retailer
- no quantity above distributor stock, no out-of-stock SKU
- no guessed unit conversion (boxes/cases rejected; litres only when they map to whole packs)
- confirmation only after the *latest* order has been read back
- every outcome (order, callback, complaint, escalation, do-not-call, insight) is a record
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from .data import DataStore

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

PIECE_UNITS = {"piece", "pieces", "pc", "pcs", "unit", "units", "pack", "packs", "packet", "packets",
               "sachet", "sachets", "bottle", "bottles", "jar", "jars", "nag", "dabba"}
LITRE_UNITS = {"litre", "litres", "liter", "liters", "l", "ltr"}
BULK_UNITS = {"box", "boxes", "case", "cases", "carton", "cartons", "dozen", "peti", "crate", "crates"}


class ToolError(Exception):
    """Returned to the model as an is_error tool_result so it can recover in conversation."""


class CallSession:
    def __init__(self, store: DataStore, retailer_id: str):
        self.store = store
        self.r = store.retailer(retailer_id)
        self.retailer_id = retailer_id
        self.distributor_id = self.r["Distributor_ID"]
        self.call_id = f"CALL-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.started = datetime.now().isoformat(timespec="seconds")
        self.identity_verified = False
        self.lines: dict[str, int] = {}  # sku_id -> units
        self.version = 0  # bumps on every order change
        self.read_back_version = -1  # version that was last read back to the retailer
        self.order_record: dict | None = None
        self.events: list[dict] = []  # callbacks, complaints, escalations, dnc, insights
        self.outcome: str | None = None
        self.language_log: list[str] = [self.r["Preferred_Language"]]

    # ---------- context ----------
    def opening_context(self) -> dict:
        """Safe to know before identity is verified: no purchase history here."""
        return {
            "retailer_id": self.retailer_id, "retailer_name": self.r["Retailer_Name"],
            "city": self.r["City"], "preferred_language": self.r["Preferred_Language"],
            "outlet_type": self.r["Outlet_Type"], "do_not_call": self.r.get("Do_Not_Call_Flag") == "Yes",
        }

    def verify_identity(self, is_retailer: bool, note: str = "") -> dict:
        self.identity_verified = bool(is_retailer)
        self._event("identity_check", verified=self.identity_verified, note=note)
        if not is_retailer:
            return {"ok": True, "instruction": "Not the retailer. Do NOT share any purchase history, order or pricing details. "
                    "Apologise, optionally ask for a good time to reach the owner, and end the call."}
        # Hand over the history right away so no model has to remember a second call.
        return {"ok": True, "verified": True, "retailer_insights": self.get_retailer_insights(),
                "next": "Ask if now is a good time, then mention their usual items (last order qty) and ask what they need."}

    def get_retailer_insights(self) -> dict:
        """Compact on purpose: small local models follow short tool results far better than long ones."""
        self._require_verified()
        rec = self.store.recommendations(self.retailer_id)
        items = {i["sku_id"]: i for i in rec["due_for_reorder"] + rec["other_regular_items"]}
        top = [{k: items[s][k] for k in ("sku_id", "product", "last_order_units", "suggested_units", "available_units",
                                         "price_per_unit_inr")} for s in rec["top_picks"]]
        others = [f"{i['sku_id']} {i['product']} (last {i['last_order_units']}"
                  + (", OUT OF STOCK" if i["available_units"] == 0 else "") + ")"
                  for s, i in items.items() if s not in rec["top_picks"]]
        return {
            "top_picks_to_lead_with": top,
            "other_regular_items": others,
            "one_cross_sell_idea": rec["cross_sell"],
            "typical_order_value_inr": rec["typical_order_value_inr"],
            "guidance": "Lead with 2-3 top picks citing last order qty; offer the cross-sell at most once, after core items.",
        }

    def search_products(self, query: str) -> dict:
        hits = self.store.search_products(query)
        res = [self.store.stock_info(self.distributor_id, p.sku_id) for p in hits]
        out = {"matches": res}
        if len(res) > 1:
            out["instruction"] = "Multiple SKUs match. Ask the retailer which pack size/variant before adding."
        elif len(res) == 1:
            out["instruction"] = ("One match. If the retailer already gave a quantity, call set_order_item now; "
                                  "otherwise ask how many.")
        if not res:
            out["instruction"] = "No Marico SKU matches. Say it is not in the catalogue; do not invent products."
        return out

    def check_stock(self, sku_id: str) -> dict:
        self._sku(sku_id)
        info = self.store.stock_info(self.distributor_id, sku_id)
        if info["available_units"] == 0:
            info["alternative"] = self.store.alternative(self.distributor_id, sku_id)
            info["instruction"] = "Out of stock. Say so plainly; offer the alternative once without pressure."
        return info

    # ---------- order state ----------
    def set_item(self, sku_id: str, quantity: float, unit: str) -> dict:
        """Add a line or set its quantity (absolute, not delta). quantity 0 removes it."""
        self._require_verified()
        p = self._sku(sku_id)
        units = self._to_units(p, quantity, unit)
        if units == 0:
            return self.remove_item(sku_id)
        avail = self.store.available(self.distributor_id, sku_id)
        if avail == 0:
            raise ToolError(f"{p.label} is OUT OF STOCK at the distributor. Not added. "
                            f"Alternative: {self.store.alternative(self.distributor_id, sku_id)}")
        if units > avail:
            raise ToolError(f"Only {avail} units of {p.label} available; requested {units}. Not added. "
                            f"Tell the retailer and ask whether to take {avail} now (and follow up for the rest) or revise.")
        if units < p.moq:
            raise ToolError(f"Minimum order for {p.label} is {p.moq} units.")
        prev = self.lines.get(sku_id)
        self.lines[sku_id] = units
        self.version += 1
        return {"ok": True, "sku_id": sku_id, "product": p.label, "units": units,
                "previous_units": prev, "line_value_inr": units * p.price, "order": self._summary()}

    def remove_item(self, sku_id: str) -> dict:
        if sku_id not in self.lines:
            raise ToolError(f"{sku_id} is not in the current order.")
        del self.lines[sku_id]
        self.version += 1
        return {"ok": True, "removed": sku_id, "order": self._summary()}

    def read_back_order(self) -> dict:
        """Returns the authoritative summary; the agent must read all of it out before confirming."""
        if not self.lines:
            raise ToolError("Order is empty.")
        self.read_back_version = self.version
        s = self._summary()
        s["instruction"] = "Read every line (product, pack, units) and the total aloud, then ask for explicit confirmation."
        return s

    def confirm_order(self, retailer_said: str) -> dict:
        self._require_verified()
        if not self.lines:
            raise ToolError("Order is empty; nothing to confirm.")
        if self.read_back_version != self.version:
            summary = self.read_back_order()
            raise ToolError("NOT CONFIRMED: the retailer has not heard the latest order. Read this order aloud now "
                            "(every line and the total) and ask them to confirm: " + json.dumps(summary, ensure_ascii=False))
        # Final stock re-check at commit time.
        for sku, units in self.lines.items():
            if units > self.store.available(self.distributor_id, sku):
                raise ToolError(f"Stock for {sku} changed; only {self.store.available(self.distributor_id, sku)} left.")
        for sku, units in self.lines.items():
            key = (self.distributor_id, sku)
            self.store.reserved[key] = self.store.reserved.get(key, 0) + units
        s = self._summary()
        self.order_record = {
            "order_id": f"ORD-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}",
            "call_id": self.call_id,
            "retailer_id": self.retailer_id,
            "retailer_name": self.r["Retailer_Name"],
            "distributor_id": self.distributor_id,
            "order_lines": s["lines"],
            "total_units": s["total_units"],
            "order_value_inr": s["total_value_inr"],
            "pricing_basis": "Distributor_Billing_Price_INR",
            "confirmation_status": "CONFIRMED",
            "confirmation_utterance": retailer_said,
            "channel": "AI_TELECALL",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.outcome = "ORDER_PLACED"
        self._write("orders", self.order_record["order_id"], self.order_record)
        return {"ok": True, "order_id": self.order_record["order_id"], "order_value_inr": s["total_value_inr"]}

    # ---------- exceptions & outcomes ----------
    def schedule_callback(self, when: str, reason: str, with_human: bool = False) -> dict:
        ev = self._event("callback", when=when, reason=reason, with_human=with_human)
        self.outcome = self.outcome or ("HUMAN_CALLBACK" if with_human else "CALLBACK_SCHEDULED")
        return {"ok": True, "callback_id": ev["id"]}

    def log_complaint(self, description: str, category: str) -> dict:
        ev = self._event("complaint", description=description, category=category, status="OPEN",
                         routed_to="Distributor sales officer / customer care")
        return {"ok": True, "ticket_id": ev["id"], "instruction": "Give the ticket id, promise follow-up within 24-48 hours; do not promise refunds or credits."}

    def escalate_to_human(self, reason: str) -> dict:
        ev = self._event("escalation", reason=reason, status="PENDING_HUMAN")
        self.outcome = self.outcome or "ESCALATED"
        return {"ok": True, "escalation_id": ev["id"], "instruction": "Tell the retailer a sales representative will call back; offer to note a convenient time."}

    def set_do_not_call(self, reason: str) -> dict:
        self._event("do_not_call", reason=reason)
        self.outcome = "DO_NOT_CALL"
        return {"ok": True, "instruction": "Acknowledge respectfully, confirm they will not be called again, and close."}

    def log_market_insight(self, insight: str, competitor: str = "") -> dict:
        ev = self._event("market_insight", insight=insight, competitor=competitor)
        return {"ok": True, "insight_id": ev["id"]}

    def note_language(self, language: str) -> dict:
        if self.language_log[-1] != language:
            self.language_log.append(language)
        return {"ok": True, "now_speaking": language}

    def end_call(self, outcome: str, summary: str) -> dict:
        # The recorded outcome must match what actually happened, whatever the model claims.
        if outcome == "ORDER_PLACED" and not self.order_record:
            raise ToolError("No order has been confirmed, so the call cannot end as ORDER_PLACED. "
                            + ("Verify identity first. " if not self.identity_verified else "")
                            + ("Read back the order and get a yes, then confirm_order. " if self.lines else "")
                            + "Tell the retailer honestly that the order is not placed yet and continue the call.")
        if self.order_record:
            outcome = "ORDER_PLACED"
        if self.lines and not self.order_record:
            self._event("unconfirmed_cart_discarded", lines=self._summary()["lines"])
        self.outcome = self.outcome or outcome
        log = self.call_log(summary)
        self._write("calls", self.call_id, log)
        return {"ok": True, "call_id": self.call_id, "outcome": self.outcome}

    def call_log(self, summary: str = "") -> dict:
        return {
            "call_id": self.call_id, "retailer_id": self.retailer_id, "distributor_id": self.distributor_id,
            "started_at": self.started, "ended_at": datetime.now().isoformat(timespec="seconds"),
            "identity_verified": self.identity_verified, "languages_used": self.language_log,
            "outcome": self.outcome, "order": self.order_record, "pending_cart": None if self.order_record else self._summary(),
            "events": self.events, "agent_summary": summary,
        }

    # ---------- helpers ----------
    def _summary(self) -> dict:
        lines = []
        for sku, units in self.lines.items():
            p = self.store.products[sku]
            lines.append({"sku_id": sku, "product": p.name, "pack_size": p.pack_size, "units": units,
                          "selling_unit": p.selling_unit, "unit_price_inr": p.price, "line_value_inr": units * p.price})
        return {"lines": lines, "total_units": sum(l["units"] for l in lines),
                "total_value_inr": sum(l["line_value_inr"] for l in lines), "version": self.version}

    def _to_units(self, p, quantity: float, unit: str) -> int:
        u = (unit or "").strip().lower()
        if quantity < 0:
            raise ToolError("Quantity cannot be negative.")
        if u in BULK_UNITS:
            raise ToolError(f"No verified '{u}' to piece conversion for {p.label}. Do not guess. "
                            f"Ask the retailer how many pieces they want (selling unit: {p.selling_unit}).")
        if u in LITRE_UNITS:
            if not p.pack_litres:
                raise ToolError(f"{p.label} is not sold by volume; ask for number of {p.selling_unit}s.")
            packs = quantity / p.pack_litres
            if abs(packs - round(packs)) > 1e-6:
                raise ToolError(f"{quantity} litres is not a whole number of {p.pack_size} packs. Clarify with the retailer.")
            return int(round(packs))
        if u in PIECE_UNITS or u == p.selling_unit.lower() or u.endswith("pack"):
            if abs(quantity - round(quantity)) > 1e-6:
                raise ToolError("Quantity must be a whole number of units.")
            return int(round(quantity))
        raise ToolError(f"Unknown unit '{unit}'. Use pieces/packs, or litres for oils. Clarify with the retailer.")

    def _sku(self, sku_id: str):
        if sku_id not in self.store.products:
            raise ToolError(f"Unknown SKU {sku_id}. Use search_products.")
        return self.store.products[sku_id]

    def _require_verified(self):
        if not self.identity_verified:
            raise ToolError("Identity not verified. Confirm you are speaking with the retailer (verify_identity) before discussing history or orders.")

    def _event(self, kind: str, **data) -> dict:
        ev = {"id": f"{kind[:3].upper()}-{uuid.uuid4().hex[:6].upper()}", "type": kind,
              "retailer_id": self.retailer_id, "call_id": self.call_id,
              "at": datetime.now().isoformat(timespec="seconds"), **data}
        self.events.append(ev)
        if kind not in ("identity_check",):
            self._write("events", ev["id"], ev)
        return ev

    def _write(self, folder: str, name: str, obj: dict):
        d = OUTPUT_DIR / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False))
