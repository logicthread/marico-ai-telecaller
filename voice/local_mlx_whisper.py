"""Local open-model STT on Apple Silicon GPU: Whisper large-v3-turbo via mlx-whisper.

Much more accurate than whisper-small on Hindi/Indic code-mixed speech, and runs on the Mac GPU.
Model via MLX_WHISPER_MODEL (default mlx-community/whisper-large-v3-turbo, ~1.6 GB, downloaded once).
"""
from __future__ import annotations

import os
import threading

from .audio import wav_to_float32
from .base import STT, Transcript
from .local_whisper import BACK, WHISPER_LANG


class MlxWhisperSTT(STT):
    name = "mlx_whisper"

    def __init__(self):
        self.repo = os.environ.get("MLX_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
        self._lock = threading.Lock()  # MLX model is not safe for concurrent calls

    def warmup(self, languages):
        import numpy as np
        self._run(np.zeros(16000, dtype="float32"), "en")

    def _run(self, audio, lang):
        import mlx_whisper
        with self._lock:
            return mlx_whisper.transcribe(audio, path_or_hf_repo=self.repo, language=lang,
                                          condition_on_previous_text=False, temperature=0.0, verbose=None)

    def _pick_language(self, audio, hint):
        """Restrict detection to {retailer language, English} - free detection confuses close Indic languages."""
        pref = WHISPER_LANG.get(hint or "")
        if pref in (None, "en"):
            return pref
        try:
            import mlx.core as mx
            from mlx_whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
            from mlx_whisper.decoding import detect_language
            from mlx_whisper.transcribe import ModelHolder
            model = ModelHolder.get_model(self.repo, mx.float16)
            mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=0)
            seg = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
            with self._lock:
                _, probs = detect_language(model, seg)
            return "en" if probs.get("en", 0) > probs.get(pref, 0) else pref
        except Exception:
            return pref

    def transcribe(self, wav_bytes, language_hint=None):
        audio = wav_to_float32(wav_bytes, 16000)
        if len(audio) < 3200:  # <0.2 s
            return Transcript("", language_hint)
        lang = self._pick_language(audio, language_hint)
        r = self._run(audio, lang)
        return Transcript(r.get("text", "").strip(), BACK.get(r.get("language"), language_hint))
