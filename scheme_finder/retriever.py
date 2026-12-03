"""Hybrid retrieval: hard eligibility filter + semantic ranking."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import Scheme, fingerprint
from .eligibility import EligibilityResult, check_eligibility
from .profile import Profile, _has_word

log = logging.getLogger(__name__)

RULE_WEIGHTS = {
    "occupation": 0.15, "social_category": 0.10, "any_of": 0.08, "gender": 0.06,
    "bpl": 0.05, "area": 0.04, "income": 0.03, "state": 0.03, "min_age": 0.01, "max_age": 0.01,
}


KEYWORD_WEIGHT = 0.08


def keyword_hits(scheme: Scheme, query_low: str) -> int:
    """Lexical half of hybrid search: how many of the scheme's curated keywords
    (English, Hinglish, Hindi) appear in the query. Catches exact terms like
    'beti' or 'thela' that embeddings can miss."""
    return sum(_has_word(query_low, [kw.lower()]) for kw in scheme.keywords)


@dataclass
class Match:
    scheme: Scheme
    similarity: float
    eligibility: EligibilityResult
    score: float


class Retriever:
    def __init__(self, schemes: list[Scheme], embedder, cache_dir: Path | None = None):
        self.schemes = schemes
        self.embedder = embedder
        self.matrix = self._load_or_build_index(cache_dir)

    def _load_or_build_index(self, cache_dir: Path | None) -> np.ndarray:
        cache_file = None
        if cache_dir is not None:
            slug = re.sub(r"[^A-Za-z0-9]+", "-", self.embedder.name)
            cache_file = Path(cache_dir) / f"index-{slug}-{fingerprint(self.schemes)[:12]}.npy"
            if cache_file.exists():
                return np.load(cache_file)
        log.info("Embedding %d schemes with %s ...", len(self.schemes), self.embedder.name)
        matrix = self.embedder.encode([s.search_text() for s in self.schemes], kind="passage")
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, matrix)
        return matrix

    def search(self, query: str, profile: Profile, k: int = 5, use_filters: bool = True,
               use_hybrid: bool = True, min_relative_score: float = 0.4) -> list[Match]:
        query_low = query.lower()
        q = self.embedder.encode([query], kind="query")[0]
        similarities = self.matrix @ q
        matches = []
        for scheme, sim in zip(self.schemes, similarities):
            elig = check_eligibility(scheme, profile)
            if use_filters and elig.status == "not_eligible":
                continue
            score = float(sim)
            if use_hybrid:
                score += KEYWORD_WEIGHT * min(keyword_hits(scheme, query_low), 2)
            if use_filters:
                # Reward schemes whose concrete rules the user is known to satisfy.
                # Specific rules (occupation, caste) say more than broad ones (state, age).
                score += sum(RULE_WEIGHTS.get(rule, 0.02) for rule in elig.passed)
                score += 0.04 if elig.status == "likely" else 0.0
            matches.append(Match(scheme, float(sim), elig, score))
        matches.sort(key=lambda m: m.score, reverse=True)
        if use_filters and matches:
            # Drop weak "filler" results far below the best match.
            cutoff = matches[0].score * min_relative_score
            matches = [m for m in matches if m.score >= cutoff]
        return matches[:k]
