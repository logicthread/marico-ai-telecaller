"""Language codes and script detection shared by all providers."""
from __future__ import annotations

# Retailer_Master language name -> BCP-47
LANG_CODES = {
    "Hindi": "hi-IN", "English": "en-IN", "Tamil": "ta-IN", "Telugu": "te-IN", "Marathi": "mr-IN",
    "Gujarati": "gu-IN", "Kannada": "kn-IN", "Malayalam": "ml-IN", "Bengali": "bn-IN",
    "Odia": "od-IN", "Assamese": "as-IN", "Punjabi": "pa-IN",
}
CODE_NAMES = {v: k for k, v in LANG_CODES.items()}

# Unicode block -> languages written in it
_SCRIPTS = [
    ((0x0900, 0x097F), ["hi-IN", "mr-IN"]),   # Devanagari
    ((0x0980, 0x09FF), ["bn-IN", "as-IN"]),   # Bengali-Assamese
    ((0x0A00, 0x0A7F), ["pa-IN"]),            # Gurmukhi
    ((0x0A80, 0x0AFF), ["gu-IN"]),
    ((0x0B00, 0x0B7F), ["od-IN"]),
    ((0x0B80, 0x0BFF), ["ta-IN"]),
    ((0x0C00, 0x0C7F), ["te-IN"]),
    ((0x0C80, 0x0CFF), ["kn-IN"]),
    ((0x0D00, 0x0D7F), ["ml-IN"]),
]


def to_code(language: str | None) -> str:
    if not language:
        return "hi-IN"
    if "-" in language:
        return language
    return LANG_CODES.get(language.strip().title(), "en-IN")


def detect_language(text: str, preferred: str | None = None) -> str:
    """Pick the language of an agent reply from its script; break ties with the retailer's preference."""
    preferred = to_code(preferred) if preferred else None
    counts: dict[int, int] = {}
    latin = 0
    for ch in text:
        o = ord(ch)
        if ch.isascii() and ch.isalpha():
            latin += 1
            continue
        for i, ((a, b), _) in enumerate(_SCRIPTS):
            if a <= o <= b:
                counts[i] = counts.get(i, 0) + 1
                break
    if not counts:
        return "en-IN" if latin else (preferred or "en-IN")
    best = max(counts, key=counts.get)
    langs = _SCRIPTS[best][1]
    return preferred if preferred in langs else langs[0]
