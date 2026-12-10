"""Data layer: loads the synthetic workbook and answers retailer/product/stock questions.

Uses only the standard library to read the .xlsx so there is no openpyxl/pandas dependency.
All business rules that need numbers (what is due, how much to suggest, cross-sell pick)
live here in plain code so the language model never has to do arithmetic.
"""
from __future__ import annotations

import math
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path

WORKBOOK = Path(__file__).resolve().parent.parent / "Marico_Synthetic_Data.xlsx"
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _read_xlsx(path: Path) -> dict[str, list[dict[str, str]]]:
    z = zipfile.ZipFile(path)
    shared = [
        "".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t"))
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS)
    ]
    names = [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", _NS)]
    sheets: dict[str, list[dict[str, str]]] = {}
    for i, name in enumerate(names, 1):
        rows = []
        for r in ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).findall(".//m:row", _NS):
            vals = []
            for c in r.findall("m:c", _NS):
                v = c.find("m:v", _NS)
                t = c.get("t")
                if t == "inlineStr":
                    vals.append("".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t")))
                elif v is None:
                    vals.append("")
                elif t == "s":
                    vals.append(shared[int(v.text)])
                else:
                    vals.append(v.text)
            rows.append(vals)
        if rows:
            header = rows[0]
            sheets[name] = [dict(zip(header, r)) for r in rows[1:] if any(r)]
    return sheets


def _num(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class Product:
    sku_id: str
    brand: str
    name: str
    pack_size: str
    category: str
    mrp: float
    price: float  # distributor billing price, used for order value
    selling_unit: str
    moq: int

    @property
    def label(self) -> str:
        return f"{self.name} {self.pack_size}"

    @property
    def pack_litres(self) -> float | None:
        m = re.match(r"([\d.]+)\s*(litre|l|ml)\b", self.pack_size.lower())
        if not m:
            return None
        q = float(m.group(1))
        return q / 1000 if m.group(2) == "ml" else q


# Cross-sell hint text in Retailer_Preferences -> candidate SKUs, in order of preference.
CROSS_SELL_MAP = {
    "Saffola Gold replenishment": ["P006", "P007"],
    "Parachute 200 ml to 500 ml trade-up": ["P001"],
    "Livon / Set Wet personal care cross-sell": ["P012", "P014", "P013", "P015"],
    "Saffola Oats cross-sell": ["P009", "P011", "P010"],
}


class DataStore:
    def __init__(self, path: Path = WORKBOOK):
        s = _read_xlsx(path)
        self.retailers = {r["Retailer_ID"]: r for r in s["Retailer_Master"]}
        self.prefs = {r["Retailer_ID"]: r for r in s["Retailer_Preferences"]}
        self.products = {
            p["SKU_ID"]: Product(
                p["SKU_ID"], p["Brand"], p["Product_Name"], p["Pack_Size"], p["Category"],
                _num(p["MRP_INR"]), _num(p["Distributor_Billing_Price_INR"]),
                p["Selling_Unit"], int(_num(p["MOQ_Units"]) or 1),
            )
            for p in s["Product_Master"]
        }
        self.history: dict[str, list[dict]] = {}
        for h in s["Purchase_History"]:
            self.history.setdefault(h["Retailer_ID"], []).append(h)
        self.inventory = {(i["Distributor_ID"], i["SKU_ID"]): i for i in s["Distributor_Inventory"]}
        self.scenarios = s.get("Call_Scenarios", [])
        # Stock reserved by orders confirmed during this run, so two calls can't sell the same units.
        self.reserved: dict[tuple[str, str], int] = {}

    # ---------- lookups ----------
    def retailer(self, rid: str) -> dict:
        if rid not in self.retailers:
            raise KeyError(f"Unknown retailer {rid}")
        return {**self.retailers[rid], **self.prefs.get(rid, {})}

    def available(self, distributor_id: str, sku_id: str) -> int:
        row = self.inventory.get((distributor_id, sku_id))
        if not row:
            return 0
        return max(0, int(_num(row["Available_Stock_Units"])) - self.reserved.get((distributor_id, sku_id), 0))

    def stock_info(self, distributor_id: str, sku_id: str) -> dict:
        p = self.products[sku_id]
        avail = self.available(distributor_id, sku_id)
        status = "Out of stock" if avail == 0 else ("Low stock" if avail < 20 else "Available")
        return {
            "sku_id": sku_id, "product": p.label, "available_units": avail, "status": status,
            "price_per_unit_inr": p.price, "mrp_inr": p.mrp, "selling_unit": p.selling_unit,
        }

    def search_products(self, query: str) -> list[Product]:
        """Loose match on brand/name/pack size. Returns every candidate so the agent can clarify."""
        q = query.lower()
        tokens = [t for t in re.split(r"[^a-z0-9.]+", q) if t]
        liquid_only = any(t in ("bottle", "oil") for t in tokens)
        stop = {"ml", "g", "kg", "litre", "liter", "ltr", "l", "bottle", "pack", "the", "of", "small", "chhota",
                "chota", "big", "bada", "large", "wala", "waala", "ka", "ki", "ke"}
        tokens = [t for t in tokens if t not in stop]
        hits = []
        for p in self.products.values():
            hay = f"{p.brand} {p.name} {p.pack_size} {p.category}".lower().replace(" ", "")
            if all(t in hay for t in tokens) and (not liquid_only or p.pack_litres):
                hits.append(p)
        return hits

    # ---------- business logic ----------
    def recommendations(self, rid: str) -> dict:
        """What to recommend and how much.

        Due rule: a SKU is due when days since its last order >= the retailer's purchase frequency.
        Suggested qty: average monthly units scaled to one purchase cycle, never below last order,
        rounded up, capped by distributor stock.
        """
        r = self.retailer(rid)
        dist = r["Distributor_ID"]
        freq = max(1.0, _num(r.get("Purchase_Frequency_Days", 30)))
        due, not_due = [], []
        for h in sorted(self.history.get(rid, []), key=lambda h: -_num(h["Average_Monthly_Quantity_Units"])):
            sku = h["SKU_ID"]
            p = self.products[sku]
            avg = _num(h["Average_Monthly_Quantity_Units"])
            last = int(_num(h["Last_Order_Quantity_Units"]))
            days = int(_num(h["Days_Since_Last_Order"]))
            cycle_qty = math.ceil(avg * freq / 30) if avg else last
            suggested = max(cycle_qty, last, p.moq)
            avail = self.available(dist, sku)
            item = {
                "sku_id": sku, "product": p.label, "last_order_units": last,
                "previous_order_units": int(_num(h["Previous_Order_Quantity_Units"])),
                "avg_monthly_units": avg, "days_since_last_order": days,
                "suggested_units": min(suggested, avail), "available_units": avail,
                "price_per_unit_inr": p.price,
            }
            if avail == 0:
                alt = self.alternative(dist, sku)
                item["note"] = "OUT OF STOCK at distributor - do not offer" + (f"; in-stock alternative: {alt['sku_id']} {alt['product']}" if alt else "")
            elif suggested > avail:
                item["note"] = f"stock limited to {avail} units"
            (due if days >= freq else not_due).append(item)
        due.sort(key=lambda i: -i["suggested_units"] * i["price_per_unit_inr"])
        top = [i for i in due if i["available_units"] > 0][:3]
        return {
            "purchase_frequency_days": freq,
            "top_picks": [i["sku_id"] for i in top],
            "due_for_reorder": due,
            "other_regular_items": not_due,
            "cross_sell": self.cross_sell(rid),
            "typical_order_value_inr": _num(r.get("Typical_Order_Value_INR")),
        }

    def cross_sell(self, rid: str) -> dict | None:
        """One relevant in-stock suggestion the retailer does not already buy regularly."""
        r = self.retailer(rid)
        hint = r.get("Cross_Sell_Opportunity", "")
        bought = {h["SKU_ID"] for h in self.history.get(rid, [])}
        for sku in CROSS_SELL_MAP.get(hint, []):
            # Saffola Gold "replenishment" is fine even if they bought it before.
            if (sku not in bought or "replenishment" in hint) and self.available(r["Distributor_ID"], sku) > 0:
                p = self.products[sku]
                return {"sku_id": sku, "product": p.label, "reason": hint, "price_per_unit_inr": p.price,
                        "available_units": self.available(r["Distributor_ID"], sku)}
        return None

    def alternative(self, distributor_id: str, sku_id: str) -> dict | None:
        """Closest in-stock substitute: same product other pack, else same brand+category."""
        p = self.products[sku_id]
        cands = [q for q in self.products.values() if q.sku_id != sku_id and self.available(distributor_id, q.sku_id) > 0]
        for rule in (lambda q: q.name == p.name, lambda q: q.brand == p.brand and q.category == p.category, lambda q: q.category == p.category):
            for q in cands:
                if rule(q):
                    return self.stock_info(distributor_id, q.sku_id)
        return None

    # ---------- when to call ----------
    def call_list(self, now: datetime | None = None) -> list[dict]:
        """Prioritised outbound list: skip do-not-call, rank by expected value, prefer current calling window."""
        now = now or datetime.now()
        out = []
        for rid in self.retailers:
            r = self.retailer(rid)
            if r.get("Do_Not_Call_Flag", "").lower() == "yes":
                continue
            rec = self.recommendations(rid)
            due_value = sum(i["suggested_units"] * i["price_per_unit_inr"] for i in rec["due_for_reorder"])
            in_window = _in_window(r.get("Preferred_Calling_Window", ""), now.time())
            out.append({
                "retailer_id": rid, "name": r["Retailer_Name"], "city": r["City"],
                "language": r["Preferred_Language"], "window": r.get("Preferred_Calling_Window"),
                "in_window_now": in_window, "due_skus": len(rec["due_for_reorder"]),
                "expected_order_value_inr": round(due_value),
            })
        out.sort(key=lambda x: (not x["in_window_now"], -x["expected_order_value_inr"]))
        return out


def _in_window(window: str, t: time) -> bool:
    m = re.match(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})", window or "")
    if not m:
        return False
    a = time(int(m.group(1)), int(m.group(2)))
    b = time(int(m.group(3)), int(m.group(4)))
    return a <= t <= b
