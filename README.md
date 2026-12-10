# AI Telecaller for General Trade

A working prototype of an AI voice agent that phones kirana retailers on behalf of a Marico distributor and takes their reorders, in the retailer's own language.

On each call the agent:

1. Greets the retailer in their preferred language and checks it is speaking to the owner.
2. Suggests the products that are due for reorder, quoting what they bought last time.
3. Takes the order, including changes ("make that 15, not 10"), against the distributor's live stock.
4. Offers an alternative when something is out of stock, and one relevant cross-sell.
5. Reads the whole order back and waits for a clear yes.
6. Writes a structured order record (JSON) for the distributor's order system.

It also handles "call me later", complaints, a wrong person answering, switching language mid-call, requests to stop calling, and handing off to a human salesperson.

Calls are simulated: you play the retailer in a web console, by voice or by typing. No real phone numbers are dialled.

The data is the synthetic workbook from the challenge: 100 retailers in 10 languages, 20 products, 10 distributors and 1,000 past orders (`Marico_Synthetic_Data.xlsx`).

---

## Contents

- [Quick start](#quick-start)
- [Choose your setup](#choose-your-setup)
- [Getting the API keys](#getting-the-api-keys)
- [Running the local models](#running-the-local-models)
- [Using the console](#using-the-console)
- [Other ways to run it](#other-ways-to-run-it)
- [How it works](#how-it-works)
- [Configuration reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)

---

## Quick start

You need **Python 3.12** (3.11 should also work; 3.12 is what it was tested on), **git**, and **Google Chrome** for the voice console.

```bash
git clone https://github.com/logicthread/marico-ai-telecaller.git
cd marico-ai-telecaller
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

On Windows, use `.venv\Scripts\pip` and `.venv\Scripts\python` instead of `.venv/bin/...`, and `copy` instead of `cp`.

Then:

1. **Give the agent a brain.** Either [install Ollama](#ollama-local-brain) (free, runs on your machine; the default), or [add an Anthropic key](#anthropic-claude-conversation) and set `LLM_PROVIDER=claude` in `.env`.
2. **Optionally, [add a Gemini key](#google-gemini-speech)** to `.env` for fast, accurate speech. Without one, speech runs on local open models.

Start the server:

```bash
.venv/bin/python server.py
```

Open **http://localhost:8000** in Chrome, pick a retailer and press **Call**.

> The install downloads PyTorch and speech libraries (a few GB). The first call that uses local speech models downloads them once (about 1.6 GB for Whisper, about 145 MB per language for the voices). After that everything is cached.

---

## Choose your setup

You choose three parts independently in `.env`: the **brain** (the language model that runs the conversation), **speech-to-text**, and **text-to-speech**. Each has a cloud option and a free local option.

| Setup | Brain | Speech | Keys needed | Best for |
|---|---|---|---|---|
| **Recommended** | Qwen3 8B, local (Ollama) | Gemini | `GEMINI_API_KEY` | Testing everything on a laptop with good speech |
| **Best quality** | Claude Opus 5.5 | Gemini or Sarvam | `ANTHROPIC_API_KEY` plus `GEMINI_API_KEY` or `SARVAM_API_KEY` | Demos: the most natural Hindi and regional conversation |
| **Fully offline** | Qwen3 8B, local | Whisper and Meta MMS, local | none | No internet or no keys; slower, more robotic voice |

- The local brain needs about **8 GB of free memory** (a 16 GB machine is recommended). Expect 5 to 15 seconds per reply. Claude replies faster and is noticeably better at Hindi and at handling the retailer politely.
- Local speech uses the GPU on Apple Silicon Macs (and NVIDIA GPUs for the voices). Otherwise it runs on the CPU and is slower.
- If a cloud speech provider fails mid-call (network, quota), that turn falls back to the local model and the call carries on.

---

## Getting the API keys

All keys go in the `.env` file in the project folder. `.env` is in `.gitignore`, so it is never committed. Don't paste keys into code, issues or chats.

### Google Gemini (speech)

Speech-to-text with `gemini-3.5-transcribe` (about 1 second per turn) and text-to-speech with `gemini-3.8-flash-lite-tts`. It handles Hindi and English mixed in one sentence, and writes each language in its own script.

1. Go to **https://aistudio.google.com** and sign in with a Google account.
2. Click **Get API key**, then **Create API key**.
3. Put it in `.env`:

   ```
   GEMINI_API_KEY=your-key-here
   ```

That's all. With the key set, the default `STT_PROVIDER=auto` and `TTS_PROVIDER=auto` switch to Gemini.

### Anthropic Claude (conversation)

The strongest brain for this task.

1. Go to **https://console.anthropic.com**, sign up and add billing.
2. Open **API keys** and create a key.
3. Put it in `.env` and switch the brain:

   ```
   ANTHROPIC_API_KEY=your-key-here
   LLM_PROVIDER=claude
   ```

### Sarvam AI (Indian-language speech, optional)

Built for Indian languages: speech-to-text `saaras:v4` and voices `bulbul:v3` in 11 languages.

1. Go to **https://dashboard.sarvam.ai**, sign up and create an API key.
2. Put it in `.env`:

   ```
   SARVAM_API_KEY=your-key-here
   ```

With both Gemini and Sarvam keys set, Gemini is tried first, then Sarvam, then the local model. To prefer Sarvam, set `STT_PROVIDER=sarvam,gemini` and `TTS_PROVIDER=sarvam,gemini`.

---

## Running the local models

### Ollama (local brain)

1. Install Ollama from **https://ollama.com/download** (macOS, Windows or Linux).
2. Download the model once (about 5 GB):

   ```bash
   ollama pull qwen3:8b
   ```

3. Keep Ollama running. The desktop app runs it in the background; otherwise run `ollama serve` in a separate terminal.
4. In `.env` (already the defaults):

   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=qwen3:8b
   ```

If memory is tight, use `qwen3:4b` (`ollama pull qwen3:4b`, then `OLLAMA_MODEL=qwen3:4b`). It is faster but weaker in Hindi.

### Local speech

Nothing to set up: the packages come with `requirements.txt`, and the models download on first use.

- Speech-to-text: Whisper large-v3-turbo on the Apple GPU (`mlx_whisper`, Apple Silicon only), otherwise faster-whisper on the CPU (`whisper`, any OS).
- Text-to-speech: Meta MMS-TTS, one voice per language (`mms`).

To force local speech even when a key is set, use `STT_PROVIDER=mlx_whisper` (or `whisper`) and `TTS_PROVIDER=mms`.

---

## Using the console

```bash
.venv/bin/python server.py
```

Open **http://localhost:8000** in **Chrome** and allow microphone access when asked.

- The badges at the top show which speech and brain providers are active.
- The list on the left is today's call list: retailers inside their calling window first, then by the value of what they are due to reorder. Do-not-call retailers are left out. Search by name, city, language or ID.
- Press **Call**. The agent speaks first; you play the retailer.
- Talk in **hands-free** mode (it detects when you stop speaking), click the mic button to talk and again to send, or type into the box and press Enter.
- **Barge-in** lets you interrupt the agent while it speaks. Use headphones with it, or the agent hears itself.
- The right panel shows the live order, call events, every tool the agent called (its reasoning trail), and the final JSON order record.

Everything a call produces is saved under `output/`:

- `output/orders/`: confirmed orders, as the JSON a distributor system would receive.
- `output/events/`: callbacks, complaints, escalations, do-not-call requests and market insights.
- `output/calls/`: the full log of each call.

Things to try: order in Hindi and switch to English mid-call; ask for more than the stock; ask for "2 boxes" instead of pieces; change a quantity before confirming; say you're not the owner; ask to be called back tomorrow.

---

## Other ways to run it

```bash
.venv/bin/python cli.py --list                    # today's prioritised call list
.venv/bin/python cli.py R003                      # a text-only call with retailer R003, in the terminal
.venv/bin/python tests/scenarios.py --dry         # check the 19 test scenarios' data, no model calls
.venv/bin/python tests/scenarios.py               # run all 19 workbook scenarios end to end
.venv/bin/python tests/scenarios.py CS03 CS07     # run selected scenarios
.venv/bin/python tests/test_pipeline.py some.wav  # offline check: audio -> speech-to-text -> order -> speech
```

**The scenario tests** replay the workbook's 19 call scenarios (interested retailer, busy retailer, out of stock, price objection, wrong person, language switch and so on). For each one, a second model plays the retailer from a short brief. Code then checks the hard facts (order lines, stock limits, identity checks), and a judge model scores how the agent behaved. Results go to `output/scenario_runs/<time>/report.md`. With the local brain this takes several minutes per scenario; with Claude it runs five scenarios at a time.

---

## How it works

```
retailer speaks (browser mic, 16 kHz audio, automatic end-of-speech)
  -> speech-to-text     voice/registry.py    gemini | sarvam | mlx_whisper | whisper | browser
  -> agent              agent/agent.py       the language model plans the call and calls tools
       brain            agent/llm.py         claude | ollama
       tools            agent/session.py     order state and business rules, enforced in code
       data             agent/data.py        workbook, recommendations, stock, call list
  -> text-to-speech     voice/registry.py    gemini | sarvam | mms | browser
agent speaks (sentence 1 plays while sentence 2 is generated)
```

**Every stage can be swapped.** Each provider sits behind one small interface. To add a speech provider, implement `STT` or `TTS` from `voice/base.py` and add one line to `voice/registry.py`. To add a language model, implement `next_turn` in `agent/llm.py`.

### Business logic

- **Who to call first** (`DataStore.call_list`): skip do-not-call retailers; rank those inside their calling window first, then by the value of items due for reorder.
- **What to suggest**: products where the days since the last order have reached the retailer's usual purchase frequency, leading with the top 3 by value.
- **How much**: the retailer's average monthly units scaled to one purchase cycle, never below their last order, and capped by stock.
- **Cross-sell**: once, after the main items, from the retailer's cross-sell hint, only if it is in stock and not already a regular item.
- **Escalation**: when the retailer asks for a person, is upset, or asks for discounts or credit the agent can't give.

### Rules the code enforces (the model cannot break them)

- No purchase history, prices or ordering until the person confirms they are the retailer.
- Never more than the distributor's available stock; out-of-stock items are refused and an alternative is offered.
- No guessed conversions: "boxes", "cases" or "peti" are refused until the retailer gives a number of pieces. Litres must map to whole packs.
- An order can only be confirmed after its latest version was read back to the retailer.
- A call can only be logged as "order placed" if an order was actually confirmed.

---

## Configuration reference

All settings live in `.env` (copied from `.env.example`). Only the keys are needed; everything else has a default.

| Setting | Default | What it does |
|---|---|---|
| `GEMINI_API_KEY` | empty | Enables Gemini speech |
| `ANTHROPIC_API_KEY` | empty | Needed when `LLM_PROVIDER=claude` |
| `SARVAM_API_KEY` | empty | Enables Sarvam speech |
| `LLM_PROVIDER` | `ollama` | `ollama` (local) or `claude` |
| `STT_PROVIDER` | `auto` | `auto`, or `gemini`, `sarvam`, `mlx_whisper`, `whisper`, `browser`; a comma list is a fallback chain |
| `TTS_PROVIDER` | `auto` | `auto`, or `gemini`, `sarvam`, `mms`, `browser`; a comma list is a fallback chain |
| `OLLAMA_MODEL` | `qwen3:8b` | Any Ollama model that supports tool calling |
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama is running |
| `OLLAMA_THINK` | `false` | `true` makes the local model reason before replying: smarter, slower |
| `AGENT_MODEL` | `claude-opus-5-5` | Claude model when `LLM_PROVIDER=claude` |
| `AGENT_EFFORT` | `low` | Claude effort: `low`, `medium` or `high` (higher is smarter and slower) |
| `GEMINI_TTS_MODEL` | `gemini-3.8-flash-lite-tts` | `gemini-3.8-flash-tts` is more expressive but slower |
| `GEMINI_TTS_VOICE` | `Kore` | Any Gemini voice name |
| `SARVAM_TTS_SPEAKER` | `priya` | Sarvam voice |
| `MLX_WHISPER_MODEL` | `mlx-community/whisper-large-v3-turbo` | Local speech-to-text model on Apple Silicon |
| `WHISPER_MODEL` | `small` | faster-whisper model on the CPU (`small`, `medium`, `large-v3`) |
| `MMS_DEVICE` | `auto` | Local voice device: `auto`, `mps`, `cuda` or `cpu` |
| `SIM_PROVIDER`, `JUDGE_PROVIDER` | same as `LLM_PROVIDER` | Brain for the simulated retailer and the judge in the scenario tests |
| `SCENARIO_WORKERS` | 1 local, 5 cloud | How many scenarios run in parallel |
| `PORT` | `8000` | Console port |

`auto` means every cloud provider whose key is set (Gemini, then Sarvam), then the local model as a fallback.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Ollama not reachable at http://localhost:11434" | Start Ollama (open the app, or run `ollama serve`) and check that `ollama list` shows `qwen3:8b`. |
| "ANTHROPIC_API_KEY is not set" | `LLM_PROVIDER=claude` needs the key in `.env`; or switch to `LLM_PROVIDER=ollama`. |
| The microphone doesn't work | Use Chrome at `http://localhost:8000` (not an IP address) and allow the microphone from the address bar. Browsers built into IDEs often block it; you can still type. |
| The first call is very slow | Local speech models are downloading or loading. The badge says "models ready" once they're warm. |
| The agent hears itself | Turn off barge-in, or use headphones. |
| Local replies are slow | Close other heavy apps (especially games using the GPU), try `qwen3:4b`, or use Claude. |
| Odia speech isn't recognised locally | Whisper has no Odia model; use Gemini or Sarvam for Odia. |
| The Assamese voice sounds Bengali | Sarvam has no Assamese voice and uses Bengali (same script). Gemini speaks Assamese. |
| `pip install` fails on torch | Use 64-bit Python 3.11 or 3.12. |

---

## Project layout

```
agent/
  agent.py           conversation loop and system prompt
  llm.py             language-model adapters (Claude, Ollama)
  session.py         one call's state and every business rule; writes the output JSON
  tools.py           the 15 tools the agent can call
  data.py            workbook loader, recommendations, stock, call list
voice/
  registry.py        picks speech providers from .env, with fallback chains
  gemini.py          Google Gemini speech-to-text and text-to-speech
  sarvam.py          Sarvam AI speech-to-text and text-to-speech
  local_mlx_whisper.py, local_whisper.py, local_mms.py   local open models
  base.py, lang.py, audio.py                              shared interfaces and helpers
web/index.html       the browser console
server.py            FastAPI server for the console
cli.py               text-only calls in the terminal
config.py            loads .env
tests/
  scenarios.py       the 19 workbook scenarios, with a simulated retailer and a judge
  test_pipeline.py   offline end-to-end check with audio
docs/                submission decks (PowerPoint and PDF) and the script that builds them
Marico_Synthetic_Data.xlsx   the challenge's synthetic data
```

## Submission decks

- [Solution presentation](docs/Solution_Presentation.pdf) ([pptx](docs/Solution_Presentation.pptx)): architecture, technology stack and key integrations, 5 slides.
- [Scalability approach](docs/Scalability_Approach.pdf) ([pptx](docs/Scalability_Approach.pptx)): scaling from a pilot to 5 lakh retailers across geographies and languages, 3 slides.
- To rebuild them: `.venv/bin/pip install python-pptx`, then `.venv/bin/python docs/build_decks.py github.com/logicthread/marico-ai-telecaller`.
