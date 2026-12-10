"""Local open-model STT: OpenAI Whisper weights via faster-whisper (CTranslate2, runs on CPU).

Model size via WHISPER_MODEL (tiny/base/small/medium/large-v3). 'small' is a good laptop default;
'medium' is noticeably better for Indian languages if the machine can take it.
Weights download once from Hugging Face on first use.
"""
from __future__ import annotations

import os

from .audio import wav_to_float32
from .base import STT, Transcript

# BCP-47 -> Whisper language code (Whisper has no Odia)
WHISPER_LANG = {"hi-IN": "hi", "en-IN": "en", "ta-IN": "ta", "te-IN": "te", "mr-IN": "mr", "gu-IN": "gu",
                "kn-IN": "kn", "ml-IN": "ml", "bn-IN": "bn", "as-IN": "as", "pa-IN": "pa"}
BACK = {v: k for k, v in WHISPER_LANG.items()}
# Light bias towards brand names. (A full initial_prompt made Whisper hallucinate product lists.)
HOTWORDS = "Parachute Saffola Livon Nihar"


class WhisperSTT(STT):
    name = "whisper"

    def __init__(self, model_size: str | None = None):
        self.model_size = model_size or os.environ.get("WHISPER_MODEL", "small")
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def warmup(self, languages):
        _ = self.model

    def _pick_language(self, audio, hint: str | None) -> str | None:
        """Choose between the retailer's language and English only.

        Free auto-detect across 99 languages often confuses close Indian languages; restricting the
        choice to {preferred, English} keeps detection reliable while still catching a switch to English.
        """
        pref = WHISPER_LANG.get(hint or "")
        if pref is None or pref == "en":
            return pref
        try:
            _, _, probs = self.model.detect_language(audio)
        except Exception:
            return pref
        p = dict(probs)
        return "en" if p.get("en", 0) > p.get(pref, 0) else pref

    def transcribe(self, wav_bytes, language_hint=None):
        audio = wav_to_float32(wav_bytes, 16000)
        if len(audio) < 1600:  # <0.1 s
            return Transcript("", language_hint)
        lang = self._pick_language(audio, language_hint)
        segments, info = self.model.transcribe(
            audio, language=lang, beam_size=1, vad_filter=True, condition_on_previous_text=False,
            hotwords=HOTWORDS, without_timestamps=True, max_new_tokens=120,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text, BACK.get(info.language, language_hint), info.language_probability)
