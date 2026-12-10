"""Swappable LLM layer.

The agent keeps its conversation in the Anthropic Messages format (user/assistant turns with
text, tool_use and tool_result blocks). A provider takes that history plus tool schemas and returns
the next assistant turn in the same format. To plug in another model, write an adapter that maps
this format to the other API and back, then register it in LLM_PROVIDERS.

    LLM_PROVIDER = claude | ollama

Each provider also offers `complete_text` (plain chat, optional JSON schema) for helpers such as the
scenario harness's simulated retailer and judge.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import SimpleNamespace


@dataclass
class LLMTurn:
    content: list            # assistant content blocks, appended to history as-is
    stop_reason: str         # "end_turn" | "tool_use" | "refusal" | ...
    text: list[str] = field(default_factory=list)
    tool_uses: list = field(default_factory=list)  # objects with .id, .name, .input


class LLM(ABC):
    name = "base"
    model = ""

    @abstractmethod
    def next_turn(self, system: str, tools: list[dict], messages: list[dict]) -> LLMTurn: ...

    @abstractmethod
    def complete_text(self, system: str, messages: list[dict], schema: dict | None = None) -> str:
        """Plain chat completion. messages: [{"role": "user"|"assistant", "content": str}]."""


class ClaudeLLM(LLM):
    """Claude via the Anthropic SDK. Model/effort from AGENT_MODEL / AGENT_EFFORT."""
    name = "claude"

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = os.environ.get("AGENT_MODEL", "claude-opus-5-5")
        self.effort = os.environ.get("AGENT_EFFORT", "low")  # short spoken turns; low keeps latency down

    def next_turn(self, system, tools, messages):
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=system,
            tools=tools,
            messages=messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
            # If Claude declines a turn, the API re-runs it on a fallback model instead of failing the call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        return LLMTurn(
            content=resp.content,
            stop_reason=resp.stop_reason,
            text=[b.text for b in resp.content if b.type == "text" and b.text.strip()],
            tool_uses=[b for b in resp.content if b.type == "tool_use"],
        )

    def complete_text(self, system, messages, schema=None):
        oc = {"effort": "low"}
        if schema:
            oc = {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}
        resp = self.client.messages.create(model=self.model, max_tokens=4000, system=system,
                                           messages=messages, output_config=oc)
        return " ".join(b.text for b in resp.content if b.type == "text").strip()


_THINK = re.compile(r"<think>.*?</think>", re.S)


def _get(block, key, default=None):
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


class OllamaLLM(LLM):
    """Local open model served by Ollama (default qwen3:8b), using Ollama's native tool calling."""
    name = "ollama"

    def __init__(self):
        import httpx
        self.http = httpx.Client(base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"), timeout=300)
        self.model = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
        self.options = {
            "temperature": float(os.environ.get("OLLAMA_TEMPERATURE", "0.3")),
            "num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "12288")),
            # Cap reply length: small models occasionally loop; a spoken turn never needs more.
            "num_predict": int(os.environ.get("OLLAMA_NUM_PREDICT", "700")),
            "repeat_penalty": 1.1,
        }
        self.think = os.environ.get("OLLAMA_THINK", "false").lower() == "true"  # off = faster spoken turns

    # ---- format conversion (Anthropic-style history <-> Ollama chat) ----
    @staticmethod
    def _tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in tools]

    @staticmethod
    def _messages(system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        names: dict[str, str] = {}  # tool_use id -> tool name
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
                continue
            if m["role"] == "assistant":
                text, calls = [], []
                for b in c:
                    t = _get(b, "type")
                    if t == "text":
                        text.append(_get(b, "text", ""))
                    elif t == "tool_use":
                        names[_get(b, "id")] = _get(b, "name")
                        calls.append({"function": {"name": _get(b, "name"), "arguments": _get(b, "input") or {}}})
                msg = {"role": "assistant", "content": " ".join(text)}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:
                for b in c:
                    t = _get(b, "type")
                    if t == "tool_result":
                        out.append({"role": "tool", "content": str(_get(b, "content", "")),
                                    "tool_name": names.get(_get(b, "tool_use_id"), "")})
                    elif t == "text":
                        out.append({"role": "user", "content": _get(b, "text", "")})
        return out

    def _chat(self, payload: dict) -> dict:
        try:
            r = self.http.post("/api/chat", json={"model": self.model, "stream": False, "think": self.think,
                                                  "options": self.options, **payload})
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Ollama not reachable at {self.http.base_url}: start it with `ollama serve` ({e})")
        if r.status_code != 200:
            raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
        return r.json()["message"]

    def next_turn(self, system, tools, messages):
        msg = self._chat({"messages": self._messages(system, messages), "tools": self._tools(tools)})
        text = _THINK.sub("", msg.get("content") or "").strip()
        content, uses = [], []
        if text:
            content.append({"type": "text", "text": text})
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tu = SimpleNamespace(id=f"call_{uuid.uuid4().hex[:10]}", name=fn.get("name", ""), input=args)
            uses.append(tu)
            content.append({"type": "tool_use", "id": tu.id, "name": tu.name, "input": tu.input})
        return LLMTurn(content=content, stop_reason="tool_use" if uses else "end_turn",
                       text=[text] if text else [], tool_uses=uses)

    def complete_text(self, system, messages, schema=None):
        payload = {"messages": [{"role": "system", "content": system}, *messages]}
        if schema:
            payload["format"] = schema
        return _THINK.sub("", self._chat(payload).get("content") or "").strip()


LLM_PROVIDERS = {"claude": ClaudeLLM, "ollama": OllamaLLM}


def build_llm(provider: str | None = None) -> LLM:
    p = (provider or os.environ.get("LLM_PROVIDER", "claude")).strip().lower()
    return LLM_PROVIDERS[p]()
