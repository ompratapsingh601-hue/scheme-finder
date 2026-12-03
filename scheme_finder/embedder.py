"""Text embedders.

- SentenceTransformerEmbedder: multilingual model (Hindi + English share one
  vector space, so a Hindi question can match an English description).
- HashingEmbedder: dependency-free fallback (character n-grams). Works offline
  and in tests; weaker at cross-lingual matching, which is why every scheme
  also carries Hindi text and bilingual keywords.
"""
from __future__ import annotations

import logging
import re
import unicodedata
import zlib

import numpy as np

log = logging.getLogger(__name__)

# Split on whitespace and punctuation only. (Python's \w does not treat Hindi
# vowel signs as word characters, so \w+ would break Devanagari words apart.)
_SPLIT = re.compile(r"[\s.,;:!?()\[\]{}\"'/|\\\-–—।₹]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "i", "my", "me", "for", "of", "to", "in",
    "and", "or", "what", "which", "can", "get", "do", "does", "any", "there", "with",
    "मैं", "मेरा", "मेरी", "मुझे", "का", "की", "के", "को", "है", "हूँ", "हूं", "हैं", "में",
    "से", "और", "या", "क्या", "कौन", "सी", "सा", "मिल", "मिलेगा", "मिलेगी", "सकता", "सकती",
}


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    return [t for t in _SPLIT.split(text) if t and t not in _STOPWORDS]


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 4096):
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in tokenize(text):
            vec[zlib.crc32(word.encode()) % self.dim] += 1.0
            padded = f"<{word}>"
            for i in range(len(padded) - 2):
                gram = padded[i:i + 3]
                vec[zlib.crc32(("#" + gram).encode()) % self.dim] += 0.5
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts])


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        # E5 models are trained with "query:" / "passage:" prefixes.
        self._prefixes = "e5" in model_name.lower()

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        if self._prefixes:
            texts = [f"{kind}: {t}" for t in texts]
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


def get_embedder(model_name: str):
    if model_name == "hashing":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(model_name)
    except Exception as exc:  # missing package, no internet, etc.
        log.warning("Could not load '%s' (%s). Falling back to offline HashingEmbedder.", model_name, exc)
        return HashingEmbedder()
