"""Voice call server: browser mic -> STT -> agent -> TTS -> browser speaker.

    .venv/bin/python server.py        then open http://localhost:8000

Every stage comes from a registry (voice/registry.py, agent/llm.py), so providers are swapped in .env.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid

from config import ROOT, load_env

load_env()

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agent.agent import SalesAgent  # noqa: E402
from agent.data import DataStore  # noqa: E402
from voice.lang import detect_language, to_code  # noqa: E402
from voice.registry import build_stt, build_tts  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")

store = DataStore()
stt = build_stt()
tts = build_tts()
calls: dict[str, dict] = {}
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "claude").strip().lower()
LLM_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b") if LLM_PROVIDER == "ollama" else os.environ.get("AGENT_MODEL", "claude-opus-5-5")
app = FastAPI(title="Marico AI Telecaller")
warm = {"stt": False, "tts": False}


def _warmup():
    langs = sorted({to_code(r["Preferred_Language"]) for r in store.retailers.values()} & {"hi-IN", "en-IN"})
    for name, comp in (("tts", tts), ("stt", stt)):
        try:
            comp.warmup(langs)
            warm[name] = True
            log.info("%s warm (%s)", name, comp.name)
        except Exception as e:  # noqa: BLE001
            log.warning("warmup %s failed: %s", name, e)


threading.Thread(target=_warmup, daemon=True).start()


def sentences(text: str, preferred: str) -> list[dict]:
    """Split a reply into sentences so the first one can play while the rest are synthesised."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?।|])\s+", text) if p.strip()]
    merged: list[str] = []
    for p in parts:
        if merged and len(merged[-1]) < 25:
            merged[-1] += " " + p
        else:
            merged.append(p)
    return [{"text": s, "lang": detect_language(s, preferred)} for s in merged]


def state(c: dict) -> dict:
    a: SalesAgent = c["agent"]
    s = a.session
    return {
        "call_id": c["id"], "ended": a.ended, "identity_verified": s.identity_verified,
        "cart": s._summary(), "order": s.order_record, "events": s.events, "outcome": s.outcome,
        "languages": s.language_log, "trace": a.trace[-30:],
    }


def reply_payload(c: dict, text: str, timings: dict, heard: dict | None = None) -> dict:
    pref = to_code(c["agent"].session.r["Preferred_Language"])
    return {"reply": text, "sentences": sentences(text, pref), "heard": heard, "timings": timings, "state": state(c)}


# ---------- API ----------
@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/config")
def config():
    return {
        "stt": {"provider": stt.name, "in_browser": stt.runs_in_browser},
        "tts": {"provider": tts.name, "in_browser": tts.runs_in_browser},
        "llm": {"provider": LLM_PROVIDER, "model": LLM_MODEL},
        "warm": warm,
        "keys": {"anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")) or LLM_PROVIDER != "claude",
                 "sarvam": bool(os.environ.get("SARVAM_API_KEY")), "gemini": bool(os.environ.get("GEMINI_API_KEY"))},
    }


@app.get("/api/retailers")
def retailers():
    ranked = {r["retailer_id"]: i for i, r in enumerate(store.call_list())}
    out = []
    for rid in store.retailers:
        r = store.retailer(rid)
        out.append({
            "retailer_id": rid, "name": r["Retailer_Name"], "city": r["City"], "state": r["State"],
            "language": r["Preferred_Language"], "lang_code": to_code(r["Preferred_Language"]),
            "segment": r["Retailer_Segment"], "outlet_type": r["Outlet_Type"], "distributor_id": r["Distributor_ID"],
            "window": r.get("Preferred_Calling_Window"), "do_not_call": r.get("Do_Not_Call_Flag") == "Yes",
            "priority": ranked.get(rid),
        })
    out.sort(key=lambda x: (x["priority"] is None, x["priority"] if x["priority"] is not None else 0))
    return out


@app.get("/api/call_list")
def call_list():
    return store.call_list()[:25]


class StartReq(BaseModel):
    retailer_id: str


@app.post("/api/call/start")
def start_call(req: StartReq):
    if req.retailer_id not in store.retailers:
        raise HTTPException(404, "Unknown retailer")
    agent = SalesAgent(store, req.retailer_id, speech_hint=tts.prompt_hint)
    c = {"id": agent.session.call_id, "agent": agent, "lock": threading.Lock()}
    calls[c["id"]] = c
    t0 = time.time()
    try:
        text = agent.start()
    except Exception as e:  # noqa: BLE001
        log.exception("agent start failed")
        if "authentication" in str(e).lower():
            raise HTTPException(502, "No Anthropic credentials: add ANTHROPIC_API_KEY to .env and restart the server.")
        raise HTTPException(502, f"Agent error: {e}")
    if agent.ended and not text:
        return JSONResponse({"skipped": "Retailer is flagged do-not-call; no call placed.", "state": state(c)})
    return reply_payload(c, text, {"llm_ms": int((time.time() - t0) * 1000)})


@app.post("/api/call/{call_id}/say")
def say(call_id: str, audio: UploadFile | None = File(None), text: str | None = Form(None),
        lang: str | None = Form(None)):
    """Retailer turn: either recorded audio (16 kHz WAV) or text (typed, or browser STT)."""
    c = calls.get(call_id)
    if not c:
        raise HTTPException(404, "Unknown call")
    a: SalesAgent = c["agent"]
    timings: dict = {}
    with c["lock"]:
        heard = {"text": text or "", "lang": lang, "provider": "typed/browser"}
        if audio is not None:
            t0 = time.time()
            try:
                tr = stt.transcribe(audio.file.read(), to_code(a.session.language_log[-1]))
            except Exception as e:  # noqa: BLE001
                raise HTTPException(502, f"Speech recognition failed: {e}")
            timings["stt_ms"] = int((time.time() - t0) * 1000)
            heard = {"text": tr.text, "lang": tr.language, "provider": stt.last_used}
        if not heard["text"].strip():
            return {"reply": "", "sentences": [], "heard": heard, "timings": timings, "state": state(c), "empty": True}
        t0 = time.time()
        try:
            reply = a.respond(heard["text"])
        except Exception as e:  # noqa: BLE001
            log.exception("agent turn failed")
            raise HTTPException(502, f"Agent error: {e}")
        timings["llm_ms"] = int((time.time() - t0) * 1000)
        return reply_payload(c, reply, timings, heard)


class TTSReq(BaseModel):
    text: str
    lang: str


@app.post("/api/tts")
def speak(req: TTSReq):
    t0 = time.time()
    try:
        s = tts.synthesize(req.text, req.lang)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"TTS failed: {e}")
    return Response(s.audio, media_type=s.mime, headers={
        "X-TTS-Provider": tts.last_used, "X-TTS-Ms": str(int((time.time() - t0) * 1000))})


@app.get("/api/call/{call_id}/state")
def get_state(call_id: str):
    c = calls.get(call_id)
    if not c:
        raise HTTPException(404, "Unknown call")
    return state(c)


@app.post("/api/call/{call_id}/hangup")
def hangup(call_id: str):
    c = calls.get(call_id)
    if not c:
        raise HTTPException(404, "Unknown call")
    a: SalesAgent = c["agent"]
    if not a.ended:
        a.session.end_call(a.session.outcome or "NO_ORDER", "Retailer hung up")
        a.ended = True
    return state(c)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    log.info("STT=%s  TTS=%s  open http://localhost:%d", stt.name, tts.name, port)
    uvicorn.run(app, host="127.0.0.1", port=port)
