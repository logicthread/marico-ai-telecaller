"""Small WAV helpers (stdlib + numpy)."""
from __future__ import annotations

import io
import wave

import numpy as np


def wav_to_float32(wav_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("Expected 16-bit PCM WAV")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != target_sr and len(x):
        n = int(len(x) * target_sr / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def float32_to_wav(x: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def concat_wavs(parts: list[bytes], gap_ms: int = 120) -> bytes:
    """Join WAVs (resampled to the first part's rate) with short silences between them."""
    if not parts:
        return float32_to_wav(np.zeros(1, dtype=np.float32), 16000)
    with wave.open(io.BytesIO(parts[0])) as w:
        sr = w.getframerate()
    gap = np.zeros(int(sr * gap_ms / 1000), dtype=np.float32)
    chunks = []
    for p in parts:
        chunks += [wav_to_float32(p, sr), gap]
    return float32_to_wav(np.concatenate(chunks), sr)
