# AI Telecaller for General Trade (Marico build challenge)

A voice agent that calls a kirana retailer, verifies who picked up, recommends products from purchase history, checks distributor stock, takes the order (including corrections), reads it back, gets explicit confirmation, and writes a structured order record for the distributor's order management system. It also handles callbacks, complaints, escalation to a human, do-not-call requests and market insights.

## Run it

```bash
cp .env.example .env        # then add your keys
.venv/bin/python server.py  # open http://localhost:8000 in Chrome
```

- **Fully local (default, no keys):** `LLM_PROVIDER=ollama` runs the conversation on Qwen3 8B via Ollama. Start it first with `~/.local/ollama/ollama serve` (the model is pulled once with `ollama pull qwen3:8b`).
- **Cloud brain:** set `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY` for Claude Opus 5.5 (better Hindi and soft skills).
- **`GEMINI_API_KEY`** (set now) switches speech to Google Gemini: `gemini-3.5-transcribe` for recognition (~1 s a turn, writes Hindi in Devanagari and English in Latin) and `gemini-3.8-flash-lite-tts` for voice (~2.5 s a sentence, reads code-mixed text and digits). The local models stay as automatic fallback.
- **`SARVAM_API_KEY`** is optional too. With both keys set, Gemini is tried first, then Sarvam, then local. Nothing else changes.

Pick a retailer, press **Call**, and play the retailer: speak in hands-free mode, click the mic, or type. The right panel shows the live order, events, every tool call the agent made, and the final JSON order record.

Other entry points:

```bash
.venv/bin/python cli.py R003                                   # text-only call
.venv/bin/python cli.py --list                                 # today's prioritised call list
.venv/bin/python tests/test_pipeline.py some_retailer_turn.wav # offline end-to-end check (scripted LLM)
.venv/bin/python tests/scenarios.py                            # the workbook's 19 Call_Scenarios (simulated retailer + judge)
```

## Pipeline: every stage is swappable

```
mic (browser, 16 kHz WAV, auto end-of-speech)
  → STT    voice/registry.py   gemini | sarvam | mlx_whisper | whisper | browser
  → Agent  agent/agent.py + agent/llm.py   claude (LLM_PROVIDER)
       (claude | ollama)
       ↳ tools → agent/session.py (order state + business rules, enforced in code)
       ↳ data  → agent/data.py   (workbook, recommendations, stock, call list)
  → TTS    voice/registry.py   gemini | sarvam | mms | browser
speaker (browser; sentence 1 plays while sentence 2 is synthesised)
```

| Stage | Interim demo (local, open models) | Final demo (Sarvam) | Other options |
|---|---|---|---|
| Speech-to-text | Whisper large-v3-turbo on Apple GPU (`mlx_whisper`) | `saaras:v4`, codemix mode, auto language detect | `whisper` (faster-whisper on CPU, any OS), `browser` (Chrome Web Speech) |
| Text-to-speech | Meta MMS-TTS, one voice per language (`mms`) | `bulbul:v3`, speaker `priya` | `browser` (OS voices) |
| Conversation | Qwen3 8B via Ollama (`ollama`) | Claude Opus 5.5 (`claude`) or keep local | add an adapter in `agent/llm.py` |

Set providers in `.env`:

- `STT_PROVIDER=auto` uses every cloud provider whose key is set (Gemini, then Sarvam), then the local model.
- A comma list such as `STT_PROVIDER=sarvam,mlx_whisper` is a fallback chain: if Sarvam errors (network, quota), that turn is served by the next provider and the call continues.

To add a provider, subclass `STT`/`TTS` in `voice/base.py` and add one line to the registry. For a new LLM, implement `LLM.next_turn` in `agent/llm.py`.

**Voice-engine hints.** Each TTS provider can add a note to the agent's prompt. MMS can't read digits or Latin letters inside Indian-language text, so with MMS the agent writes brand names and numbers in the native script. Gemini and Sarvam read code-mixed text natively, so they add no note.

## Business logic (where it lives)

- **When to call** (`DataStore.call_list`): skip do-not-call retailers; rank retailers in their calling window first, then by the expected value of items due for reorder.
- **What to recommend**: products whose days since last order ≥ the retailer's purchase frequency. Lead with the top 3 by value.
- **How much**: average monthly units scaled to one purchase cycle, never below the last order, capped by available stock.
- **When to cross-sell**: once, after the core items are captured, from the retailer's cross-sell hint, only if in stock and not already a regular item.
- **When to escalate**: the retailer asks for a human, is upset, or asks for discounts or credit the agent can't grant.

### Rules enforced in code (`agent/session.py`), not just in the prompt

- No purchase history or ordering until the person confirms they are the retailer (wrong-person safety).
- No quantity above distributor stock; no out-of-stock SKU. An in-stock alternative is offered instead.
- No guessed unit conversion: "boxes", "cases" and "peti" are refused until the retailer gives a number of pieces. Litres must map to whole packs.
- Confirmation is refused unless the latest version of the order was read back.
- Every outcome is written to `output/` as JSON: `orders/`, `events/` (callbacks, complaints, escalations, do-not-call, insights) and `calls/` (full call log).

## Notes

- The first run downloads Whisper large-v3-turbo (about 1.6 GB) and the MMS voices (about 145 MB per language) from Hugging Face. They're cached after that.
- Whisper has no Odia model. Odia speech recognition needs Sarvam or the browser provider.
- Sarvam has no Assamese voice, so Assamese is spoken with the Bengali voice (same script).
- Real phone calls are out of scope (the brief says calls must be simulated). A telephony provider would replace the browser mic and speaker. The STT, agent and TTS layers stay the same.

## Submission decks

- [`docs/Solution_Presentation.pptx`](docs/Solution_Presentation.pptx): architecture, technology stack and key integrations (5 slides)
- [`docs/Scalability_Approach.pptx`](docs/Scalability_Approach.pptx): scaling from a pilot to 5 lakh retailers across geographies and languages (3 slides)
- Regenerate both with `pip install python-pptx` then `.venv/bin/python docs/build_decks.py github.com/logicthread/marico-ai-telecaller`
