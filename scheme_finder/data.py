"""Load and validate the scheme database (data/schemes.json)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_FIELDS = [
    "id", "name", "state", "categories", "eligibility",
    "benefits", "documents", "how_to_apply", "source_url",
]
ALLOWED_ELIGIBILITY_KEYS = {
    "occupations", "min_age", "max_age", "gender", "max_annual_income",
    "social_categories", "requires_bpl", "area", "any_of", "other",
}


class SchemeDataError(ValueError):
    pass


@dataclass
class Scheme:
    id: str
    name: str
    state: str
    categories: list[str]
    eligibility: dict
    benefits: str
    documents: list[str]
    how_to_apply: str
    source_url: str
    name_hi: str = ""
    level: str = "central"
    benefits_hi: str = ""
    how_to_apply_hi: str = ""
    keywords: list[str] = field(default_factory=list)
    last_verified: str | None = None

    @property
    def conditions(self) -> list[str]:
        """Free-text conditions we can't check automatically."""
        return list(self.eligibility.get("other", []))

    def search_text(self) -> str:
        """Bilingual text that gets embedded for semantic search."""
        parts = [
            self.name, self.name_hi, " ".join(self.categories),
            " ".join(self.eligibility.get("occupations", []) or []),
            self.benefits, self.benefits_hi, " ".join(self.keywords),
            *self.conditions,
        ]
        return ". ".join(p for p in parts if p)


def _validate(raw: dict, index: int) -> None:
    missing = [f for f in REQUIRED_FIELDS if f not in raw]
    if missing:
        raise SchemeDataError(f"Scheme #{index} ({raw.get('id', '?')}) is missing: {missing}")
    unknown = set(raw["eligibility"]) - ALLOWED_ELIGIBILITY_KEYS
    if unknown:
        raise SchemeDataError(f"Scheme '{raw['id']}' has unknown eligibility keys: {sorted(unknown)}")
    gender = raw["eligibility"].get("gender", "any")
    if gender not in {"any", "female", "male"}:
        raise SchemeDataError(f"Scheme '{raw['id']}' has invalid gender '{gender}'")


def load_schemes(path: str | Path) -> list[Scheme]:
    raw_list = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw_list, list) or not raw_list:
        raise SchemeDataError("schemes.json must be a non-empty JSON list")
    seen: set[str] = set()
    schemes = []
    for i, raw in enumerate(raw_list):
        _validate(raw, i)
        if raw["id"] in seen:
            raise SchemeDataError(f"Duplicate scheme id: {raw['id']}")
        seen.add(raw["id"])
        known = {k: v for k, v in raw.items() if k in Scheme.__dataclass_fields__}
        schemes.append(Scheme(**known))
    return schemes


def fingerprint(schemes: list[Scheme]) -> str:
    """Hash of the searchable content, used to invalidate the embedding cache."""
    blob = "\n".join(f"{s.id}|{s.search_text()}" for s in schemes)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
