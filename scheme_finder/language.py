"""Detect whether the user wrote in Hindi (Devanagari), Hinglish (Roman-script Hindi) or English."""
from __future__ import annotations

import re

_HINGLISH_MARKERS = {
    "hai", "hain", "hu", "hoon", "hun", "mera", "meri", "mere", "mujhe", "mai", "main",
    "kya", "kaun", "kaunsi", "konsi", "yojana", "yojna", "milega", "milegi", "chahiye",
    "kisan", "mahila", "aurat", "ladki", "saal", "gaon", "gaanv", "sarkari", "paisa",
    "kitna", "kaise", "liye", "ke", "ki", "ka", "nahi", "aur",
}


def detect_language(text: str) -> str:
    """Return 'hi', 'hinglish' or 'en'."""
    devanagari = len(re.findall(r"[ऀ-ॿ]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if devanagari and devanagari >= 0.3 * (devanagari + latin):
        return "hi"
    words = re.findall(r"[a-z]+", text.lower())
    markers = sum(w in _HINGLISH_MARKERS for w in words)
    # Need several markers AND a meaningful share, so long English text that merely
    # mentions "Yojana" or "Kisan" is not mistaken for Hinglish.
    if markers >= 2 and markers / max(len(words), 1) >= 0.2:
        return "hinglish"
    return "en"
