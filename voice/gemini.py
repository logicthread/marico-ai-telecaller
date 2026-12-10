"""Google Gemini speech providers. Set GEMINI_API_KEY in .env.

STT: gemini-3.5-transcribe (dedicated low-latency transcription; handles Hindi/English code-mix,
     writes each language in its own script). ~1 s per short turn.
TTS: gemini-3.8-flash-lite-tts (fast) or gemini-3.8-flash-tts (more expressive). Language is detected
     from the text itself; 100+ languages incl. Hindi, Tamil, Telugu, Marathi, Bengali, Gujarati,
     Kannada, Malayalam, Odia, Assamese. Returns 24 kHz mono WAV.
REST: POST https://generativelanguage.googleapis.com/v1beta/models/<model>:generateContent
"""
from __future__ import annotations

import base64
import os

import httpx

from .audio import float32_to_wav
from .base import STT, TTS, Speech, Transcript
from .lang import detect_language

BASE = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")


class GeminiError(RuntimeError):
    pass


def _key() -> str:
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k:
        raise GeminiError("GEMINI_API_KEY is not set")
    return k


def _generate(model: str, body: dict, timeout: float = 30) -> list[dict]:
    r = httpx.post(f"{BASE}/models/{model}:generateContent", headers={"x-goog-api-key": _key()},
                   json=body, timeout=timeout)
    if r.status_code != 200:
        raise GeminiError(f"Gemini {model} {r.status_code}: {r.text[:300]}")
    cands = r.json().get("candidates") or []
    if not cands:
        raise GeminiError(f"Gemini {model}: no candidates ({r.text[:200]})")
    return cands[0].get("content", {}).get("parts", [])


class GeminiSTT(STT):
    name = "gemini"

    def __init__(self):
        self.model = os.environ.get("GEMINI_STT_MODEL", "gemini-3.5-transcribe")

    def transcribe(self, wav_bytes, language_hint=None):
        parts = _generate(self.model, {"contents": [{"parts": [
            {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_bytes).decode()}}]}]})
        text = " ".join((p.get("audioTranscription") or {}).get("text") or p.get("text", "") for p in parts).strip()
        # The transcript is written in the spoken language's script, so the script tells us the language.
        return Transcript(text, detect_language(text, language_hint) if text else language_hint)


class GeminiTTS(TTS):
    name = "gemini"
    prompt_hint = ""  # reads code-mixed Hindi/English, digits and brand names natively

    def __init__(self):
        self.model = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
        self.voice = os.environ.get("GEMINI_TTS_VOICE", "Kore")

    def synthesize(self, text, language):
        parts = _generate(self.model, {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.voice}}},
            },
        }, timeout=60)
        for p in parts:
            d = p.get("inlineData")
            if d:
                audio = base64.b64decode(d["data"])
                if audio[:4] == b"RIFF":
                    return Speech(audio)
                # Raw 16-bit PCM (e.g. "audio/L16;rate=24000"): wrap it in a WAV header.
                import numpy as np
                rate = int(d.get("mimeType", "").split("rate=")[-1]) if "rate=" in d.get("mimeType", "") else 24000
                return Speech(float32_to_wav(np.frombuffer(audio, dtype="<i2").astype("float32") / 32768, rate))
        raise GeminiError("Gemini TTS returned no audio")
