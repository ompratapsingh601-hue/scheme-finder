"""Week-1 helper: turn an official scheme PDF/text into a draft JSON entry.

    python scripts/extract_scheme.py path/to/guidelines.pdf --url https://official.site/scheme

The LLM drafts the entry; YOU must review it before adding it to data/schemes.json.
Drafts are written to data/drafts/<id>.json with "last_verified": null.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheme_finder.config import ROOT  # noqa: E402
from scheme_finder.data import ALLOWED_ELIGIBILITY_KEYS, REQUIRED_FIELDS  # noqa: E402
from scheme_finder.llm import get_llm  # noqa: E402
from scheme_finder.profile import OCCUPATIONS, SOCIAL_CATEGORIES  # noqa: E402

EXAMPLE = json.loads((ROOT / "data" / "schemes.json").read_text(encoding="utf-8"))[0]

PROMPT = f"""Convert the official scheme document below into ONE JSON object with exactly this
structure (example):
{json.dumps(EXAMPLE, ensure_ascii=False, indent=1)}

Rules:
- eligibility keys allowed: {sorted(ALLOWED_ELIGIBILITY_KEYS)}
- occupations must come from {OCCUPATIONS}; social_categories from {SOCIAL_CATEGORIES}
- Put any rule that doesn't fit those keys into eligibility.other as plain English sentences.
- Copy amounts and limits EXACTLY from the document. If unsure, leave them out.
- Write benefits_hi and how_to_apply_hi in simple Hindi (Devanagari).
- keywords: 6-12 words people might type, in English, Hinglish and Hindi.
- Set last_verified to null.
Return ONLY the JSON.

DOCUMENT:
"""


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # pip install pypdf
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path, help="PDF or .txt of the official guidelines")
    parser.add_argument("--url", required=True, help="Official source URL for the scheme")
    parser.add_argument("--max-chars", type=int, default=30000)
    args = parser.parse_args()

    llm = get_llm()
    if not llm.available:
        raise SystemExit("This script needs an LLM: set ANTHROPIC_API_KEY or LLM_PROVIDER=ollama in .env")

    text = read_text(args.file)[: args.max_chars]
    raw = llm.complete("You convert government documents into precise JSON.", PROMPT + text, max_tokens=3000)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise SystemExit(f"LLM did not return JSON:\n{raw}")
    entry = json.loads(match.group(0))
    entry["source_url"] = args.url
    entry["last_verified"] = None

    missing = [f for f in REQUIRED_FIELDS if f not in entry]
    bad_keys = set(entry.get("eligibility", {})) - ALLOWED_ELIGIBILITY_KEYS
    out_dir = ROOT / "data" / "drafts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{entry.get('id', args.file.stem)}.json"
    out.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Draft written to {out}")
    if missing or bad_keys:
        print(f"⚠ Fix before using - missing: {missing}, unknown eligibility keys: {sorted(bad_keys)}")
    print("Review every amount/limit against the source, set last_verified to today's date, "
          "then paste it into data/schemes.json.")


if __name__ == "__main__":
    main()
