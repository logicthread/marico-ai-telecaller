"""Local open-model TTS: Meta MMS-TTS (VITS) via Hugging Face transformers. Runs on CPU.

One small model (~145 MB) per language, downloaded on first use:
facebook/mms-tts-hin, -tam, -tel, -mar, -guj, -kan, -mal, -ben, -ory, -asm, -eng.

MMS voices read only their own script and cannot read digits, so the text is split into runs:
native-script runs go to that language's model, Latin/number runs ("Parachute 500 ml") go to the
English model with numbers spelled out. That is how Indian sales calls actually sound (code-mixed).
"""
from __future__ import annotations

import re
import threading

from .audio import concat_wavs, float32_to_wav
from .base import TTS, Speech

MMS_CODES = {"hi-IN": "hin", "en-IN": "eng", "ta-IN": "tam", "te-IN": "tel", "mr-IN": "mar", "gu-IN": "guj",
             "kn-IN": "kan", "ml-IN": "mal", "bn-IN": "ben", "od-IN": "ory", "as-IN": "asm", "pa-IN": "pan"}

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    for div, word in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand"), (100, "hundred")):
        if n >= div:
            rest = n % div
            return number_words(n // div) + " " + word + ("" if rest == 0 else " " + number_words(rest))
    return str(n)


def _english_ready(s: str) -> str:
    s = re.sub(r"(\d+)\.(\d+)", lambda m: f"{m.group(1)} point {' '.join(m.group(2))}", s)
    s = re.sub(r"\d+", lambda m: f" {number_words(int(m.group()))} ", s)
    s = re.sub(r"\bml\b", "M L", s, flags=re.I)
    s = re.sub(r"\bkg\b", "kilo", s, flags=re.I)
    s = s.replace("₹", " rupees ").replace("&", " and ")
    return re.sub(r"\s+", " ", s).strip()


def _runs(text: str) -> list[tuple[bool, str]]:
    """Split into (is_latin, chunk) runs. Spaces/punctuation stick to the current run."""
    runs: list[list] = []
    for ch in text:
        if ch.isascii() and (ch.isalnum() or ch in "₹%"):
            latin = True
        elif ch.isalpha() or (0x0900 <= ord(ch) <= 0x0DFF):
            latin = False
        else:
            if runs:
                runs[-1][1] += ch
            continue
        if runs and runs[-1][0] == latin:
            runs[-1][1] += ch
        else:
            runs.append([latin, ch])
    return [(l, c.strip()) for l, c in runs if c.strip(" ,.;:!?-")]


class MmsTTS(TTS):
    name = "mms"
    # One model call per sentence is ~0.3 s; every switch to the English model costs another call.
    prompt_hint = ("VOICE ENGINE NOTE: the voice can only read one script at a time. When speaking an Indian language, "
                   "write EVERYTHING in that language's script: brand names transliterated (e.g. पैराशूट, सफोला गोल्ड, "
                   "पाँच सौ एम एल), and all numbers and prices as words in that language (पंद्रह पीस, एक सौ छिहत्तर रुपये). "
                   "No digits or Latin letters unless you are speaking English.")

    def __init__(self):
        import os
        import torch
        dev = os.environ.get("MMS_DEVICE", "auto")
        self.device = (("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
                       if dev == "auto" else dev)
        self._models: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self._uroman = None

    def supports(self, language):
        return language in MMS_CODES

    def warmup(self, languages):
        for l in set(languages) | {"en-IN"}:
            if l in MMS_CODES:
                self._load(MMS_CODES[l])

    def _load(self, iso: str):
        with self._lock:
            if iso not in self._models:
                from transformers import AutoTokenizer, VitsModel
                repo = f"facebook/mms-tts-{iso}"
                self._models[iso] = (VitsModel.from_pretrained(repo).eval().to(self.device), AutoTokenizer.from_pretrained(repo))
        return self._models[iso]

    def _say(self, iso: str, text: str):
        import torch
        model, tok = self._load(iso)
        if getattr(tok, "is_uroman", False):
            if self._uroman is None:
                import uroman
                self._uroman = uroman.Uroman()
            text = self._uroman.romanize_string(text)
        inputs = tok(text, return_tensors="pt")
        if inputs["input_ids"].shape[-1] == 0:
            return None
        with torch.inference_mode():
            wav = model(**{k: v.to(self.device) for k, v in inputs.items()}).waveform[0].float().cpu().numpy()
        return float32_to_wav(wav, model.config.sampling_rate)

    def synthesize(self, text, language):
        iso = MMS_CODES.get(language, "eng")
        parts = []
        for is_latin, chunk in _runs(text):
            if is_latin or iso == "eng":
                audio = self._say("eng", _english_ready(chunk).lower())
            else:
                audio = self._say(iso, chunk)
            if audio:
                parts.append(audio)
        return Speech(concat_wavs(parts, gap_ms=60))
