"""Picks STT/TTS providers from config, with automatic fallback.

    STT_PROVIDER = auto | gemini | sarvam | mlx_whisper | whisper | browser
    TTS_PROVIDER = auto | gemini | sarvam | mms | browser

'auto' = every cloud provider whose key is set (Gemini, then Sarvam), then the local open model as fallback.
A comma list ("sarvam,whisper") is a fallback chain: if the first provider errors (network,
quota), the next one serves that turn so the call never dies mid-conversation.

To add a provider: implement voice.base.STT / TTS, then add one line to STT_PROVIDERS / TTS_PROVIDERS.
"""
from __future__ import annotations

import logging
import os

from .base import STT, TTS, BrowserSTT, BrowserTTS, Speech, Transcript

log = logging.getLogger("voice")


def _lazy(module: str, cls: str):
    def make():
        mod = __import__(f"voice.{module}", fromlist=[cls])
        return getattr(mod, cls)()
    return make


STT_PROVIDERS = {
    "gemini": _lazy("gemini", "GeminiSTT"),
    "sarvam": _lazy("sarvam", "SarvamSTT"),
    "whisper": _lazy("local_whisper", "WhisperSTT"),          # faster-whisper, CPU, any OS
    "mlx_whisper": _lazy("local_mlx_whisper", "MlxWhisperSTT"),  # Whisper large-v3-turbo on Apple GPU
    "browser": BrowserSTT,
}
TTS_PROVIDERS = {
    "gemini": _lazy("gemini", "GeminiTTS"),
    "sarvam": _lazy("sarvam", "SarvamTTS"),
    "mms": _lazy("local_mms", "MmsTTS"),
    "browser": BrowserTTS,
}


class ChainSTT(STT):
    def __init__(self, providers: list[STT]):
        self.providers = providers
        self.name = "+".join(p.name for p in providers)
        self.runs_in_browser = providers[0].runs_in_browser
        self.last_used = providers[0].name

    def transcribe(self, wav_bytes, language_hint=None) -> Transcript:
        err = None
        for p in self.providers:
            try:
                t = p.transcribe(wav_bytes, language_hint)
                self.last_used = p.name
                return t
            except Exception as e:  # noqa: BLE001 - any provider failure falls through to the next
                log.warning("STT %s failed: %s", p.name, e)
                err = e
        raise RuntimeError(f"All STT providers failed: {err}")

    def warmup(self, languages):
        for p in self.providers:
            p.warmup(languages)


class ChainTTS(TTS):
    def __init__(self, providers: list[TTS]):
        self.providers = providers
        self.name = "+".join(p.name for p in providers)
        self.runs_in_browser = providers[0].runs_in_browser
        self.prompt_hint = providers[0].prompt_hint
        self.last_used = providers[0].name

    def synthesize(self, text, language) -> Speech:
        err = None
        for p in self.providers:
            if not p.supports(language):
                continue
            try:
                s = p.synthesize(text, language)
                self.last_used = p.name
                return s
            except Exception as e:  # noqa: BLE001
                log.warning("TTS %s failed: %s", p.name, e)
                err = e
        raise RuntimeError(f"No TTS provider could speak {language}: {err}")

    def warmup(self, languages):
        for p in self.providers:
            p.warmup(languages)


def _names(var: str, local: str) -> list[str]:
    v = os.environ.get(var, "auto").strip().lower()
    if v == "auto":
        cloud = [n for n, key in (("gemini", "GEMINI_API_KEY"), ("sarvam", "SARVAM_API_KEY"))
                 if os.environ.get(key, "").strip()]
        return cloud + [local]
    return [x.strip() for x in v.split(",") if x.strip()]


def _local_stt() -> str:
    import importlib.util
    import platform
    if platform.system() == "Darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_whisper"):
        return "mlx_whisper"
    return "whisper"


def build_stt() -> ChainSTT:
    return ChainSTT([STT_PROVIDERS[n]() for n in _names("STT_PROVIDER", _local_stt())])


def build_tts() -> ChainTTS:
    return ChainTTS([TTS_PROVIDERS[n]() for n in _names("TTS_PROVIDER", "mms")])
