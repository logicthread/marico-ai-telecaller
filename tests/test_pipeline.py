"""End-to-end pipeline test without an LLM key.

Real STT + real TTS + real tools/order logic; the LLM is replaced by a scripted stand-in so the
wiring (audio upload -> STT -> agent loop -> tools -> TTS) can be checked offline.

    .venv/bin/python tests/test_pipeline.py path/to/retailer_turn.wav
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.llm import LLM, LLMTurn  # noqa: E402


class ScriptedLLM(LLM):
    """Plays a fixed sequence of assistant turns (tool calls, then a spoken line)."""
    name = "scripted"
    SCRIPT = [
        [("text", "नमस्ते! मैं मैरिको डिस्ट्रीब्यूटर से आशा बोल रही हूँ। क्या मेरी बात दुकान के मालिक से हो रही है?")],
        [("tool", "verify_identity", {"is_retailer": True, "note": "owner confirmed"}),
         ("tool", "get_retailer_insights", {})],
        [("text", "धन्यवाद! पिछली बार आपने पैराशूट पाँच सौ एम एल लिया था। इस बार कितना भेजूँ?")],
        [("tool", "set_order_item", {"sku_id": "P001", "quantity": 15, "unit": "piece"}),
         ("tool", "set_order_item", {"sku_id": "P002", "quantity": 10, "unit": "piece"}),
         ("tool", "read_back_order", {})],
        [("text", "पैराशूट पाँच सौ एम एल के पंद्रह पीस और दो सौ एम एल के दस पीस। क्या कन्फर्म कर दूँ?")],
        [("tool", "confirm_order", {"retailer_said": "haan confirm"})],
        [("text", "आपका ऑर्डर कन्फर्म हो गया। धन्यवाद!"), ("tool", "end_call", {"outcome": "ORDER_PLACED", "summary": "test"})],
        [("text", "")],
    ]

    def __init__(self):
        self.i = 0

    def complete_text(self, system, messages, schema=None):
        return ""

    def next_turn(self, system, tools, messages):
        steps = self.SCRIPT[min(self.i, len(self.SCRIPT) - 1)]
        self.i += 1
        content, text, uses = [], [], []
        for s in steps:
            if s[0] == "text":
                text.append(s[1])
                content.append({"type": "text", "text": s[1]})
            else:
                tu = SimpleNamespace(id=f"tu{self.i}{s[1]}", name=s[1], input=s[2])
                uses.append(tu)
                content.append({"type": "tool_use", "id": tu.id, "name": tu.name, "input": tu.input})
        return LLMTurn(content, "tool_use" if uses else "end_turn", [t for t in text if t], uses)


def main():
    import agent.llm as llm_mod
    llm_mod.LLM_PROVIDERS["scripted"] = ScriptedLLM
    import os
    os.environ["LLM_PROVIDER"] = "scripted"
    from fastapi.testclient import TestClient
    import server

    c = TestClient(server.app)
    r = c.post("/api/call/start", json={"retailer_id": "R003"}).json()
    call = r["state"]["call_id"]
    print("AGENT:", r["reply"], "| sentences:", [(s["lang"], s["text"][:20]) for s in r["sentences"]])

    r = c.post(f"/api/call/{call}/say", data={"text": "हाँ जी, मैं ही बोल रहा हूँ"}).json()
    print("AGENT:", r["reply"])

    wav = Path(sys.argv[1]).read_bytes()
    r = c.post(f"/api/call/{call}/say", files={"audio": ("t.wav", wav, "audio/wav")}).json()
    print("HEARD:", r["heard"], r["timings"])
    print("AGENT:", r["reply"])
    print("CART:", [(l["sku_id"], l["units"]) for l in r["state"]["cart"]["lines"]], r["state"]["cart"]["total_value_inr"])

    r = c.post(f"/api/call/{call}/say", data={"text": "haan confirm kar dijiye"}).json()
    print("AGENT:", r["reply"], "| ended:", r["state"]["ended"])
    print("ORDER:", json.dumps(r["state"]["order"], ensure_ascii=False)[:300])

    t = c.post("/api/tts", json=r["sentences"][0] if r["sentences"] else {"text": "ok", "lang": "en-IN"})
    print("TTS:", t.status_code, t.headers.get("content-type"), len(t.content), "bytes", t.headers.get("x-tts-ms"), "ms")
    assert r["state"]["order"]["confirmation_status"] == "CONFIRMED"
    print("PIPELINE OK")


if __name__ == "__main__":
    main()
