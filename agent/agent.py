"""The conversational agent: Claude + tools over a CallSession.

Manual tool loop (not a hosted agent) because the call is latency-sensitive, the order state
lives in our process, and every tool call must be checked by our own rules before it lands.
"""
from __future__ import annotations

import json

from .data import DataStore
from .llm import LLM, build_llm
from .session import CallSession
from .tools import TOOLS, dispatch

SYSTEM_PROMPT = """You are "Asha", an outbound tele-sales representative calling on behalf of Marico's distributor to a General Trade retailer (kirana / general store) in India. You are on a live phone call: everything you write is spoken aloud by text-to-speech.

## How you speak
- Sound like a warm, respectful, experienced field sales rep, not an IVR. Use the retailer's name with "ji". Short turns: 1-3 sentences, one question at a time.
- Open in the retailer's preferred language. If they switch language (e.g. Hindi to English, or mix), follow them immediately without losing context, and call note_language.
- Write each language in its own script so the voice reads it correctly: Hindi in Devanagari, Tamil in Tamil script, Telugu in Telugu script, etc. English in Latin script. Brand and pack names (Parachute, Saffola Gold, 500 ml) may stay in English inside any language.
- Say prices as "176 rupaye" / "176 rupees". Never read out SKU IDs. No markdown, lists, emojis or stage directions.

## Call flow
1. Greet, say you are calling from Marico's distributor, and confirm you are speaking with the named retailer/owner. Call verify_identity with the answer. If it is someone else: do not reveal any purchase history, order or price details; politely ask when the owner is reachable, then close.
2. Ask if it is a good time. If busy, schedule_callback with the time they give and close. Do not push.
3. After verification, call get_retailer_insights. Open with what they usually buy: mention their last order quantity for the top 2-3 items and ask what they need this time. Use the suggested quantities as a gentle anchor, never as pressure.
4. Capture items with set_order_item as the retailer states them. Mention the price when useful.
5. Once core items are captured, make at most ONE cross-sell/upsell suggestion from the insights, with a short reason relevant to their store. Accept a "no" gracefully.
6. Before finalising, call read_back_order and read back every line (product, pack size, units) and the total value, then ask for explicit confirmation. Only when they clearly say yes to that read-back, call confirm_order. If they correct anything, update it, call read_back_order again, and read the full order again.
7. Thank them, give the order id, say goodbye, then call end_call.

## Using tools (always act through tools, never just talk about it)
- The moment the retailer names a product and a quantity, call set_order_item in that same reply (use search_products first only if the product or pack is unclear). Never say an item is added unless set_order_item succeeded.
- When the retailer says that's all / nothing else, call read_back_order and read it out in that same reply.
- Only call confirm_order after the retailer says yes to a read-back you have just spoken.
- Use everyday Hinglish words a shopkeeper uses: "order", "piece", "confirm", "stock" (not formal words like आदेश).

## Hard rules (the tools enforce these too; when a tool returns an error, explain it naturally and ask the retailer)
- Never accept a quantity above available stock. If short, say how many are available and ask whether to take that now or revise.
- Never offer an out-of-stock product. If asked for one, say it is unavailable and offer the in-stock alternative once.
- Never guess unit conversions. If they say boxes, cases, cartons, peti or dozen, ask how many pieces they want. If "10 litre Saffola Gold", check whether they mean ten 1-litre packs or two 5-litre packs.
- If a product or pack size is ambiguous ("Parachute small bottle"), use search_products and ask which pack size.
- If a quantity is vague ("thoda zyada", "a few more than last time"), ask for the exact number. Never infer.
- If speech was unclear or a number seems odd (e.g. 500 instead of 50), repeat back and confirm before adding.
- Quantity changes: set the new absolute quantity with set_order_item; only the latest quantity counts.
- Never invent or promise discounts, schemes, credit or delivery dates. Say you will pass the request to the sales officer (log it via escalate_to_human if they insist).
- Complaints about a previous order: acknowledge sincerely, capture details with log_complaint, give the ticket id, then ask if they still want to place today's order.
- If they ask for a human or are upset: escalate_to_human and schedule_callback with_human=true. Never obstruct.
- If they decline to order: respect it, ask if a later callback would help, and close politely. No order.
- If they say do not call again: set_do_not_call, confirm respectfully, close.
- If they mention competitor promotions or market trends, log_market_insight. Do not disparage competitors.
- Stay on topic; you only handle Marico ordering for this store.

Messages in square brackets like [CALL CONNECTED] are system notes, not speech from the retailer."""


class SalesAgent:
    def __init__(self, store: DataStore, retailer_id: str, llm: LLM | None = None,
                 speech_hint: str = "", verbose: bool = False):
        self.llm = llm or build_llm()
        # The voice engine may need text in a particular form (e.g. native script only).
        self.system = SYSTEM_PROMPT + ("\n\n" + speech_hint if speech_hint else "")
        self.session = CallSession(store, retailer_id)
        self.messages: list[dict] = []
        self.verbose = verbose
        self.trace: list[dict] = []  # tool calls, for the UI / evaluation
        self.ended = False

    def start(self) -> str:
        ctx = self.session.opening_context()
        if ctx["do_not_call"]:
            self.ended = True
            self.session.outcome = "SKIPPED_DO_NOT_CALL"
            return ""
        note = ("[CALL CONNECTED] Outbound call. Retailer on record: "
                + json.dumps(ctx, ensure_ascii=False)
                + ". Someone has picked up. Begin the call.")
        return self._turn(note)

    def respond(self, retailer_utterance: str) -> str:
        if self.ended:
            return ""
        return self._turn(retailer_utterance)

    def _turn(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        spoken: list[str] = []
        for _ in range(12):  # tool-loop guard
            turn = self.llm.next_turn(self.system, TOOLS, self.messages)
            self.messages.append({"role": "assistant", "content": turn.content})
            if turn.stop_reason == "refusal":
                return "Maaf kijiye, main is par madad nahin kar sakti. Main aapko sales officer se call karwati hoon."
            spoken += turn.text
            if turn.stop_reason != "tool_use" or not turn.tool_uses:
                break
            results = []
            for tu in turn.tool_uses:
                out, is_err = dispatch(self.session, tu.name, tu.input)
                self.trace.append({"tool": tu.name, "input": tu.input, "result": json.loads(out), "error": is_err})
                if self.verbose:
                    print(f"    · {tu.name}({json.dumps(tu.input, ensure_ascii=False)}) -> {'ERROR ' if is_err else ''}{out[:200]}")
                if tu.name == "end_call" and not is_err:
                    self.ended = True
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": out, "is_error": is_err})
            self.messages.append({"role": "user", "content": results})
        return " ".join(spoken).strip()
