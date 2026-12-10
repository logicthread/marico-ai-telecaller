"""Sarvam AI speech providers (final demo). Just set SARVAM_API_KEY in .env.

STT: POST https://api.sarvam.ai/speech-to-text  (saaras:v4, auto language detect, code-mix aware)
TTS: POST https://api.sarvam.ai/text-to-speech  (bulbul:v3, 11 Indian languages incl. English)
Docs: https://docs.sarvam.ai/api-reference
"""
from __future__ import annotations

import base64
import json
import os

import httpx

from .audio import concat_wavs
from .base import STT, TTS, Speech, Transcript

BASE = os.environ.get("SARVAM_BASE_URL", "https://api.sarvam.ai")
TTS_LANGS = {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}
# Bulbul has no Assamese voice; Assamese uses the Bengali-Assamese script, so the Bengali voice reads it closest.
TTS_FALLBACK = {"as-IN": "bn-IN"}
KEYTERMS = ["Marico", "Parachute", "Saffola Gold", "Saffola Oats", "Livon", "Set Wet", "Nihar", "Advansed"]


class SarvamError(RuntimeError):
    pass


def _key() -> str:
    k = os.environ.get("SARVAM_API_KEY", "").strip()
    if not k:
        raise SarvamError("SARVAM_API_KEY is not set")
    return k


def _post(path: str, **kw) -> dict:
    r = httpx.post(f"{BASE}{path}", headers={"api-subscription-key": _key()}, timeout=30, **kw)
    if r.status_code != 200:
        raise SarvamError(f"Sarvam {path} {r.status_code}: {r.text[:300]}")
    return r.json()


class SarvamSTT(STT):
    name = "sarvam"

    def __init__(self):
        self.model = os.environ.get("SARVAM_STT_MODEL", "saaras:v4")
        # codemix keeps English words (brands, numbers) in Latin script inside Indian-language text
        self.mode = os.environ.get("SARVAM_STT_MODE", "codemix")

    def transcribe(self, wav_bytes, language_hint=None):
        data = {"model": self.model, "mode": self.mode, "language_code": "unknown"}
        if self.model.endswith("v4"):
            data["keyterms"] = json.dumps(KEYTERMS)
        j = _post("/speech-to-text", files={"file": ("audio.wav", wav_bytes, "audio/wav")}, data=data)
        return Transcript(j.get("transcript", "").strip(), j.get("language_code") or language_hint,
                          j.get("language_probability"))


class SarvamTTS(TTS):
    name = "sarvam"
    prompt_hint = ""  # Bulbul reads code-mixed text, digits and English brand names natively

    def __init__(self):
        self.model = os.environ.get("SARVAM_TTS_MODEL", "bulbul:v3")
        self.speaker = os.environ.get("SARVAM_TTS_SPEAKER", "priya")
        self.pace = float(os.environ.get("SARVAM_TTS_PACE", "1.05"))

    def supports(self, language):
        return language in TTS_LANGS or language in TTS_FALLBACK

    def synthesize(self, text, language):
        lang = TTS_FALLBACK.get(language, language)
        if lang not in TTS_LANGS:
            lang = "en-IN"
        chunks = [text[i:i + 2400] for i in range(0, len(text), 2400)] or [" "]
        parts = []
        for c in chunks:
            j = _post("/text-to-speech", json={
                "text": c, "language_code": lang, "model": self.model, "speaker": self.speaker,
                "pace": self.pace, "speech_sample_rate": 22050, "enable_preprocessing": True,
            })
            parts += [base64.b64decode(a) for a in j.get("audios", [])]
        return Speech(parts[0] if len(parts) == 1 else concat_wavs(parts, gap_ms=0))
