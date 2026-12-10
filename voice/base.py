"""Swappable voice components.

Each stage of the call pipeline is an interface. Any implementation can be swapped in via config
(.env) without touching the rest:

    microphone -> [STT] -> text -> [Agent / LLM] -> text -> [TTS] -> speaker

Add a new provider by subclassing STT or TTS and registering it in voice/registry.py.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Transcript:
    text: str
    language: str | None = None  # BCP-47, e.g. "hi-IN", "en-IN"
    confidence: float | None = None


@dataclass
class Speech:
    audio: bytes
    mime: str = "audio/wav"


class STT(ABC):
    name = "base"
    runs_in_browser = False  # True = transcription happens client-side; server never gets audio

    @abstractmethod
    def transcribe(self, wav_bytes: bytes, language_hint: str | None = None) -> Transcript:
        """wav_bytes: 16 kHz mono PCM WAV. language_hint: retailer's preferred language (BCP-47)."""

    def warmup(self, languages: list[str]) -> None:
        """Optional: preload models so the first call is not slow."""


class TTS(ABC):
    name = "base"
    runs_in_browser = False
    # Extra instruction appended to the agent's system prompt so its text suits this voice engine
    # (e.g. engines that cannot read digits or Latin script inside Indic text).
    prompt_hint = ""

    @abstractmethod
    def synthesize(self, text: str, language: str) -> Speech:
        """language: BCP-47, e.g. "hi-IN"."""

    def supports(self, language: str) -> bool:
        return True

    def warmup(self, languages: list[str]) -> None:
        pass


class BrowserSTT(STT):
    """Chrome Web Speech API does recognition on the client. Zero download, needs internet in Chrome."""
    name = "browser"
    runs_in_browser = True

    def transcribe(self, wav_bytes, language_hint=None):
        raise RuntimeError("Browser STT runs client-side")


class BrowserTTS(TTS):
    """Browser speechSynthesis voices on the client. Quality depends on the OS voices installed."""
    name = "browser"
    runs_in_browser = True

    def synthesize(self, text, language):
        raise RuntimeError("Browser TTS runs client-side")
