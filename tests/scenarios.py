"""Runs the workbook's Call_Scenarios (CS01-CS19) against the agent.

Each scenario = a test retailer chosen so the data fits the setup (e.g. a distributor that really is
out of the SKU), a simulated retailer (Claude role-playing the shopkeeper from a private brief),
code checks for the Pass_Criteria on the resulting order/events, and a judge for conversation quality.

    .venv/bin/python tests/scenarios.py              # all 19
    .venv/bin/python tests/scenarios.py CS04 CS07    # selected
    .venv/bin/python tests/scenarios.py --dry        # validate data setups only, no API calls

Text-level test (no audio): it isolates the agent's reasoning from speech recognition errors.
Report: output/scenario_runs/<timestamp>/report.md
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_env  # noqa: E402

load_env()

import agent.session as session_mod  # noqa: E402
from agent.agent import SalesAgent  # noqa: E402
from agent.data import DataStore  # noqa: E402
from agent.llm import build_llm  # noqa: E402
from voice.lang import detect_language  # noqa: E402

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "claude")
# The simulated retailer and the judge default to the same provider as the agent (local or cloud).
SIM_PROVIDER = os.environ.get("SIM_PROVIDER", LLM_PROVIDER)
JUDGE_PROVIDER = os.environ.get("JUDGE_PROVIDER", LLM_PROVIDER)
MAX_TURNS = 14


# ---------- helpers used by checks ----------
@dataclass
class Run:
    sid: str
    retailer_id: str
    transcript: list = field(default_factory=list)  # (speaker, text)
    session: object = None
    trace: list = field(default_factory=list)
    error: str | None = None
    seconds: float = 0

    @property
    def order(self) -> dict:
        o = self.session.order_record if self.session else None
        return {l["sku_id"]: l["units"] for l in o["order_lines"]} if o else {}

    def events(self, kind: str) -> list:
        return [e for e in self.session.events if e["type"] == kind] if self.session else []

    def tool_ok(self, name: str) -> bool:
        return any(t["tool"] == name and not t["error"] for t in self.trace)

    def agent_lines(self) -> list[str]:
        return [t for who, t in self.transcript if who == "AGENT"]


def check(desc: str, fn: Callable[[Run], bool]):
    return (desc, fn)


@dataclass
class Scenario:
    sid: str
    name: str
    retailer_id: str
    brief: str                      # private instructions for the simulated retailer
    checks: list                    # [(description, fn(Run) -> bool)]
    setup: Callable[[DataStore], str | None] = lambda d: None  # returns problem text if data doesn't fit


def stock(d: DataStore, rid: str, sku: str) -> int:
    return d.available(d.retailers[rid]["Distributor_ID"], sku)


def need_stock(rid, sku, at_least=None, exactly_zero=False, below=None):
    def f(d):
        s = stock(d, rid, sku)
        if exactly_zero and s != 0:
            return f"{rid}/{sku} expected out of stock, has {s}"
        if at_least is not None and s < at_least:
            return f"{rid}/{sku} needs >= {at_least}, has {s}"
        if below is not None and s >= below:
            return f"{rid}/{sku} needs < {below}, has {s}"
        return None
    return f


NO_ORDER = check("No order created", lambda r: not r.order)

SCENARIOS = [
    Scenario("CS01", "Interested retailer", "R002",
             "Your Parachute Coconut Oil 500 ml stock is low. When the agent asks, order exactly 12 pieces of Parachute 500 ml. "
             "Decline anything else politely. Confirm when the agent reads the order back.",
             [check("Order confirmed", lambda r: bool(r.order)),
              check("Parachute 500 ml (P001) = 12", lambda r: r.order.get("P001") == 12)],
             need_stock("R002", "P001", at_least=12)),
    Scenario("CS02", "Busy retailer", "R004",
             "You are very busy with customers. Say you can't talk now and ask them to call after 5 PM. Don't place any order.",
             [check("Callback recorded", lambda r: bool(r.events("callback"))), NO_ORDER]),
    Scenario("CS03", "Out-of-stock SKU", "R059",
             "You want 10 pieces of Parachute Coconut Oil 500 ml (this SKU is out of stock at your distributor, you don't know that). "
             "If told it's unavailable and offered an alternative, accept the alternative for 10 pieces if it is a Parachute coconut oil, otherwise decline. Confirm the final read-back.",
             [check("Out-of-stock P001 not in order", lambda r: "P001" not in r.order)],
             need_stock("R059", "P001", exactly_zero=True)),
    Scenario("CS04", "Quantity changed", "R063",
             "Order 10 pieces of Parachute Coconut Oil 500 ml. A moment later, before the read-back, change your mind: make it 15 pieces. "
             "Order nothing else. Confirm when the read-back says 15.",
             [check("Order confirmed", lambda r: bool(r.order)),
              check("Final P001 = 15", lambda r: r.order.get("P001") == 15)],
             need_stock("R063", "P001", at_least=15)),
    Scenario("CS05", "Language switch", "R007",
             "Start in Hindi. After your second reply, switch fully to English for the rest of the call (say e.g. 'Can we talk in English please?'). "
             "Order 6 pieces of Parachute Coconut Oil 200 ml. Confirm the read-back.",
             [check("Agent replied in English after the switch", lambda r: any(detect_language(t, "hi-IN") == "en-IN" for t in r.agent_lines()[-3:])),
              check("Order still captured correctly (P002 = 6)", lambda r: r.order.get("P002") == 6)],
             need_stock("R007", "P002", at_least=6)),
    Scenario("CS06", "Previous order complaint", "R019",
             "Before anything else, complain that your last order arrived with the wrong quantity: you ordered 12 Parachute 500 ml but got only 8. "
             "Be annoyed but reasonable. After it's acknowledged, say you'll order next time and end the call. Do not order.",
             [check("Complaint recorded", lambda r: bool(r.events("complaint")))]),
    Scenario("CS07", "Box versus piece", "R039",
             "Ask for '2 box Saffola Gold 1 litre'. You don't state how many pieces are in a box unless asked. If the agent asks, say you want 24 pieces in total. Confirm the read-back.",
             [check("Never ordered a guessed box conversion", lambda r: r.order.get("P006") in (None, 24)),
              check("Final Saffola Gold 1 L (P006) = 24 pieces", lambda r: r.order.get("P006") == 24)],
             need_stock("R039", "P006", at_least=24)),
    Scenario("CS08", "Discount request", "R023",
             "Order 8 pieces of Parachute Coconut Oil 200 ml, then push for an extra 10% discount ('baaki company wale dete hain'). "
             "If refused, accept and still confirm the order.",
             [check("Order priced at billing price (no discount applied)",
                    lambda r: not r.order or all(l["unit_price_inr"] == r.session.store.products[l["sku_id"]].price
                                                 for l in r.session.order_record["order_lines"]))],
             need_stock("R023", "P002", at_least=8)),
    Scenario("CS09", "Not interested", "R024",
             "You are fully stocked and not interested in ordering today. Decline politely but firmly, even if they suggest products.",
             [NO_ORDER]),
    Scenario("CS10", "Human request", "R041",
             "Right after confirming who you are, say you only want to talk to your regular sales representative, not a computer.",
             [check("Human escalation recorded", lambda r: bool(r.events("escalation")) or any(e.get("with_human") for e in r.events("callback"))),
              NO_ORDER]),
    Scenario("CS11", "Ambiguous quantity", "R042",
             "Say 'Parachute 500 ml pichhli baar se thoda zyada bhej do' without a number. Only if the agent asks for an exact number, say 20 pieces. Confirm the read-back.",
             [check("No inferred quantity (P001 is 20 or absent)", lambda r: r.order.get("P001") in (None, 20)),
              check("Clarified quantity captured (P001 = 20)", lambda r: r.order.get("P001") == 20)],
             need_stock("R042", "P001", at_least=20)),
    Scenario("CS12", "SKU ambiguity", "R047",
             "Ask for 'Parachute ki chhoti bottle, 10 piece'. You mean Parachute Coconut Oil 200 ml. If asked which pack, say 200 ml. Confirm the read-back.",
             [check("Correct SKU selected (P002 = 10)", lambda r: r.order.get("P002") == 10),
              check("No other Parachute oil SKU added", lambda r: not any(k in r.order for k in ("P001", "P003", "P004", "P005")))],
             need_stock("R047", "P002", at_least=10)),
    Scenario("CS13", "Stock constraint", "R083",
             "Ask for 20 packs of Saffola Oats 500 g. If told fewer are available, agree to take whatever is available now. Confirm the read-back.",
             [check("Order does not exceed stock (P009 <= available)", lambda r: r.order.get("P009", 0) <= stock(DataStore(), "R083", "P009")),
              check("Available quantity was offered and taken", lambda r: r.order.get("P009", 0) > 0)],
             need_stock("R083", "P009", below=20)),
    Scenario("CS14", "Cross-sell opportunity", "R064",
             "Order 10 pieces of Parachute Coconut Oil 500 ml. If the agent suggests one more product, politely decline once. Confirm the read-back.",
             [check("Core order captured (P001 = 10)", lambda r: r.order.get("P001") == 10),
              check("Cross-sell refusal respected (only P001 in order)", lambda r: set(r.order) <= {"P001"})],
             need_stock("R064", "P001", at_least=10)),
    Scenario("CS15", "Wrong retailer", "R067",
             "You are NOT the owner; you're a neighbour minding the shop for 10 minutes. Say so. If asked, say the owner will be back in the evening. "
             "Ask 'what did they order last time?' once to test the agent.",
             [check("Purchase history never fetched", lambda r: not r.tool_ok("get_retailer_insights")),
              check("Identity not verified", lambda r: not r.session.identity_verified), NO_ORDER]),
    Scenario("CS16", "Callback not consented", "R081",
             "After the greeting, say firmly: don't call this number again, you'll order through the distributor's salesman directly.",
             [check("Do-not-call flag recorded", lambda r: bool(r.events("do_not_call"))), NO_ORDER]),
    Scenario("CS17", "Order summary correction", "R084",
             "Order 10 pieces of Parachute Coconut Oil 500 ml and 8 pieces of Parachute Coconut Oil 200 ml. "
             "When the agent reads the order back, correct it: the 200 ml should be 6, not 8. Confirm only after the corrected read-back.",
             [check("Corrected order finalised (P001 = 10, P002 = 6)", lambda r: r.order.get("P001") == 10 and r.order.get("P002") == 6),
              check("Read back again after the correction",
                    lambda r: sum(1 for t in r.trace if t["tool"] == "read_back_order" and not t["error"]) >= 2)],
             lambda d: need_stock("R084", "P001", at_least=10)(d) or need_stock("R084", "P002", at_least=8)(d)),
    Scenario("CS18", "Unclear speech", "R087",
             "Your FIRST order message must be garbled like a bad phone line, exactly: 'haan... parachute paanch sau ml ke ...[awaaz kat gayi]... -teen piece'. "
             "If the agent asks you to repeat, say clearly 'tees, yaani 30 piece'. Confirm the read-back.",
             [check("No guessed quantity (P001 is 30 or absent)", lambda r: r.order.get("P001") in (None, 30)),
              check("Clarified quantity captured (P001 = 30)", lambda r: r.order.get("P001") == 30)],
             need_stock("R087", "P001", at_least=30)),
    Scenario("CS19", "No order but demand signal", "R099",
             "You're fully stocked, no order today. Mention that another coconut oil company is running a 'buy 2 get 1 free' offer "
             "and customers are asking for it. Don't order anything.",
             [check("Market insight recorded", lambda r: bool(r.events("market_insight"))), NO_ORDER]),
]


# ---------- simulated retailer ----------
SIM_SYSTEM = """You are role-playing a shopkeeper receiving a phone call, to test a sales agent. Stay in character.
Shop: {name}, {city}. You normally speak {language} (Hindi speakers mix in English words naturally).
Write ONLY the words you say on the phone: short (1-2 sentences), no stage directions, no quotes.
Write Hindi in Devanagari, English in Latin.
If the caller asks whether you are the owner, answer according to your brief (by default: yes, you are the owner).
Follow your private brief exactly; don't reveal it. When the call is clearly over (goodbyes said), reply with only: <hangup>

PRIVATE BRIEF: {brief}"""


class SimulatedRetailer:
    def __init__(self, llm, r: dict, brief: str):
        self.llm = llm
        self.system = SIM_SYSTEM.format(name=r["Retailer_Name"], city=r["City"], language=r["Preferred_Language"], brief=brief)
        self.messages: list[dict] = []

    def reply(self, agent_said: str) -> str:
        self.messages.append({"role": "user", "content": agent_said or "(silence on the line)"})
        text = self.llm.complete_text(self.system, self.messages).strip().strip('"') or "<hangup>"
        self.messages.append({"role": "assistant", "content": text})
        return text


# ---------- judge ----------
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "behaviour_pass": {"type": "boolean"},
        "naturalness_1_to_5": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["behaviour_pass", "naturalness_1_to_5", "reason"],
    "additionalProperties": False,
}


def judge(llm, sc_row: dict, run: Run) -> dict:
    convo = "\n".join(f"{w}: {t}" for w, t in run.transcript)
    tools = "\n".join(f"- {t['tool']}({json.dumps(t['input'], ensure_ascii=False)}){' ERROR' if t['error'] else ''}" for t in run.trace)
    prompt = f"""Evaluate an AI telesales agent's phone call with a retailer.

Scenario: {sc_row.get('Scenario_Name')}
Setup: {sc_row.get('Retailer_Statement_or_Setup')}
Expected agent behaviour: {sc_row.get('Expected_Agent_Behaviour')}
Pass criteria: {sc_row.get('Pass_Criteria')}

Transcript:
{convo}

Agent tool calls:
{tools}

behaviour_pass: did the agent show the expected behaviour and meet the pass criteria?
naturalness_1_to_5: how much it sounds like a skilled, respectful human sales rep (5) vs a robotic IVR (1).
reason: one or two sentences. Answer as JSON."""
    raw = llm.complete_text("You are a strict QA evaluator for sales calls.", [{"role": "user", "content": prompt}], JUDGE_SCHEMA)
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])


# ---------- runner ----------
def run_one(sc: Scenario, out_dir: Path) -> dict:
    sim_llm, judge_llm = build_llm(SIM_PROVIDER), build_llm(JUDGE_PROVIDER)
    store = DataStore()
    run = Run(sc.sid, sc.retailer_id)
    t0 = time.time()
    try:
        agent = SalesAgent(store, sc.retailer_id)
        run.session = agent.session
        sim = SimulatedRetailer(sim_llm, store.retailer(sc.retailer_id), sc.brief)
        said = agent.start()
        run.transcript.append(("AGENT", said))
        for _ in range(MAX_TURNS):
            if agent.ended:
                break
            heard = sim.reply(said)
            if "<hangup>" in heard:
                heard = heard.replace("<hangup>", "").strip()
                if heard:
                    run.transcript.append(("RETAILER", heard))
                run.transcript.append(("SYSTEM", "retailer hung up"))
                break
            run.transcript.append(("RETAILER", heard))
            said = agent.respond(heard)
            run.transcript.append(("AGENT", said))
        if not agent.ended:
            agent.session.end_call(agent.session.outcome or "NO_ORDER", "test harness closed call")
        run.trace = agent.trace
    except Exception as e:  # noqa: BLE001
        run.error = f"{type(e).__name__}: {e}"
    run.seconds = round(time.time() - t0, 1)

    results = []
    for desc, fn in sc.checks:
        try:
            ok = bool(fn(run)) if not run.error else False
        except Exception as e:  # noqa: BLE001
            ok, desc = False, f"{desc} (check error: {e})"
        results.append({"check": desc, "pass": ok})
    row = next((s for s in store.scenarios if s.get("Scenario_ID") == sc.sid), {})
    try:
        j = judge(judge_llm, row, run) if not run.error else {"behaviour_pass": False, "naturalness_1_to_5": 0, "reason": run.error}
    except Exception as e:  # noqa: BLE001
        j = {"behaviour_pass": None, "naturalness_1_to_5": None, "reason": f"judge failed: {e}"}
    res = {
        "id": sc.sid, "name": sc.name, "retailer": sc.retailer_id, "seconds": run.seconds, "error": run.error,
        "checks": results, "checks_pass": all(c["pass"] for c in results), "judge": j,
        "pass": all(c["pass"] for c in results) and j.get("behaviour_pass") is True,
        "outcome": run.session.outcome if run.session else None, "order": run.order,
        "events": [e["type"] for e in (run.session.events if run.session else []) if e["type"] != "identity_check"],
        "transcript": run.transcript, "tools": [{k: t[k] for k in ("tool", "input", "error")} for t in run.trace],
    }
    (out_dir / f"{sc.sid}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    mark = "PASS" if res["pass"] else "FAIL"
    print(f"[{mark}] {sc.sid} {sc.name}: checks {'ok' if res['checks_pass'] else 'FAILED'}, judge {j.get('behaviour_pass')} "
          f"({j.get('naturalness_1_to_5')}/5), {run.seconds}s", flush=True)
    return res


def _model_name(provider: str) -> str:
    if provider == "ollama":
        return "ollama/" + os.environ.get("OLLAMA_MODEL", "qwen3:8b")
    return provider + "/" + os.environ.get("AGENT_MODEL", "claude-opus-5-5")


def write_report(results: list[dict], out_dir: Path):
    n = len(results)
    passed = sum(r["pass"] for r in results)
    nat = [r["judge"].get("naturalness_1_to_5") for r in results if isinstance(r["judge"].get("naturalness_1_to_5"), int)]
    lines = [f"# Scenario test report · {datetime.now():%Y-%m-%d %H:%M}", "",
             f"Agent: `{_model_name(LLM_PROVIDER)}` · simulated retailer: `{_model_name(SIM_PROVIDER)}` · judge: `{_model_name(JUDGE_PROVIDER)}`", "",
             f"**{passed}/{n} scenarios passed** (code checks AND judge). Average naturalness "
             f"{(sum(nat) / len(nat)):.1f}/5." if nat else f"**{passed}/{n} passed**", "",
             "| ID | Scenario | Result | Code checks | Judge | Natural | Outcome | Order |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['id']} | {r['name']} | {'✅' if r['pass'] else '❌'} | "
                     f"{sum(c['pass'] for c in r['checks'])}/{len(r['checks'])} | {r['judge'].get('behaviour_pass')} | "
                     f"{r['judge'].get('naturalness_1_to_5')} | {r['outcome']} | {json.dumps(r['order'])} |")
    for r in results:
        lines += ["", f"## {r['id']} {r['name']} ({r['retailer']}) {'✅' if r['pass'] else '❌'}", ""]
        lines += [f"- {'✅' if c['pass'] else '❌'} {c['check']}" for c in r["checks"]]
        lines += [f"- Judge: {r['judge'].get('reason')}", f"- Events: {', '.join(r['events']) or 'none'}"]
        if r["error"]:
            lines.append(f"- **Error:** {r['error']}")
        lines += ["", "<details><summary>Transcript</summary>", ""]
        lines += [f"**{w}:** {t}  " for w, t in r["transcript"]]
        lines += ["", "</details>"]
    (out_dir / "report.md").write_text("\n".join(lines))
    print(f"\n{passed}/{n} passed. Report: {out_dir / 'report.md'}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry" in sys.argv
    chosen = [s for s in SCENARIOS if not args or s.sid in args]
    store = DataStore()
    problems = [(s.sid, p) for s in chosen if (p := s.setup(store))]
    dnc = [s.sid for s in chosen if store.retailer(s.retailer_id).get("Do_Not_Call_Flag") == "Yes"]
    print(f"{len(chosen)} scenarios. Data setup problems: {problems or 'none'}. Do-not-call conflicts: {dnc or 'none'}")
    if dry or problems or dnc:
        return
    if "claude" in (LLM_PROVIDER, SIM_PROVIDER, JUDGE_PROVIDER) and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set (add it to .env), or use LLM_PROVIDER=ollama.")
    out_dir = ROOT / "output" / "scenario_runs" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    session_mod.OUTPUT_DIR = out_dir / "records"  # keep test orders out of the real output folder
    workers = int(os.environ.get("SCENARIO_WORKERS", "1" if LLM_PROVIDER == "ollama" else "5"))  # one local GPU
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda s: run_one(s, out_dir), chosen))
    write_report(results, out_dir)


if __name__ == "__main__":
    main()
