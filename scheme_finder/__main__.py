"""Command-line chat:  python -m scheme_finder   (or pass a question as arguments)."""
from __future__ import annotations

import logging
import sys

from .pipeline import SchemeFinder


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    finder = SchemeFinder()
    print(f"[embedder: {finder.embedder.name} | llm: {finder.llm.name}]")

    if len(sys.argv) > 1:
        print(finder.ask(" ".join(sys.argv[1:])).answer)
        return

    print("Yojana Mitra - ask in Hindi or English. Type 'reset' to start over, 'exit' to quit.\n")
    profile = None
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit"}:
            break
        if message.lower() == "reset":
            profile = None
            print("(profile cleared)\n")
            continue
        if not message:
            continue
        reply = finder.ask(message, profile)
        profile = reply.profile
        print(f"\nBot: {reply.answer}\n\n[profile: {profile.known()}]\n")


if __name__ == "__main__":
    main()
