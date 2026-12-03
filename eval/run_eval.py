"""Evaluate retrieval quality and safety.

    python eval/run_eval.py              # uses EMBEDDING_MODEL from .env
    python eval/run_eval.py --model hashing

Metrics (top-k results per query):
- Recall@k:           share of expected schemes that appear in the results
- Hit@1:              the first result is one of the expected schemes
- Wrong-eligibility:  share of queries that show a scheme the user is NOT eligible for
                      (the safety metric - should be ~0 with filters on)
- Language match:     the reply is in the language the user wrote in (template mode)

Compares three systems (an ablation): semantic only, + keyword hybrid, + eligibility filter.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scheme_finder import SchemeFinder  # noqa: E402
from scheme_finder.config import EMBEDDING_MODEL  # noqa: E402
from scheme_finder.embedder import get_embedder  # noqa: E402
from scheme_finder.language import detect_language  # noqa: E402
from scheme_finder.llm import NoLLM  # noqa: E402


def evaluate(finder: SchemeFinder, cases: list[dict], use_filters: bool, use_hybrid: bool, k: int) -> dict:
    recall_sum = hits = recall_n = wrong = lang_ok = 0
    failures = []
    for case in cases:
        reply = finder.ask(case["query"], use_filters=use_filters, use_hybrid=use_hybrid)
        ids = [m.scheme.id for m in reply.matches[:k]]
        if case["expected"]:
            found = [e for e in case["expected"] if e in ids]
            recall_sum += len(found) / len(case["expected"])
            recall_n += 1
            hits += bool(ids) and ids[0] in case["expected"]
            if len(found) < len(case["expected"]):
                failures.append(f"MISS  {case['query'][:60]!r} expected {case['expected']} got {ids}")
        shown_bad = [b for b in case["must_not"] if b in ids]
        if shown_bad:
            wrong += 1
            failures.append(f"WRONG {case['query'][:60]!r} showed ineligible {shown_bad}")
        expected_lang = "en" if case["lang"] == "hinglish" else case["lang"]  # template replies in English
        lang_ok += detect_language(reply.answer) == expected_lang
    n = len(cases)
    return {
        "recall": recall_sum / recall_n if recall_n else 0.0,
        "hit1": hits / recall_n if recall_n else 0.0,
        "wrong": wrong / n,
        "lang": lang_ok / n,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=EMBEDDING_MODEL)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--testset", type=Path, default=ROOT / "eval" / "testset.json")
    args = parser.parse_args()

    cases = json.loads(args.testset.read_text(encoding="utf-8"))
    # Offline LLM so results are deterministic and free; retrieval is what we measure.
    finder = SchemeFinder(embedder=get_embedder(args.model), llm=NoLLM(), top_k=args.k)
    print(f"Embedder: {finder.embedder.name} | {len(cases)} queries | k={args.k}\n")

    results = {
        "Semantic search only": evaluate(finder, cases, False, False, args.k),
        "Hybrid (semantic + keywords)": evaluate(finder, cases, False, True, args.k),
        "Hybrid + eligibility filter (final)": evaluate(finder, cases, True, True, args.k),
    }

    table = [
        f"| System | Recall@{args.k} | Hit@1 | Wrong-eligibility ↓ | Language match |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        table.append(f"| {name} | {r['recall']:.0%} | {r['hit1']:.0%} | {r['wrong']:.0%} | {r['lang']:.0%} |")
    report = "\n".join(table)
    print(report)

    print("\nRemaining failures (filtered system):")
    for line in results["Hybrid + eligibility filter (final)"]["failures"] or ["none 🎉"]:
        print("  " + line)

    out = ROOT / "eval" / "results.md"
    out.write_text(f"# Evaluation results\n\nEmbedder: `{finder.embedder.name}`, "
                   f"{len(cases)} queries, k={args.k}\n\n{report}\n", encoding="utf-8")
    print(f"\nSaved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
