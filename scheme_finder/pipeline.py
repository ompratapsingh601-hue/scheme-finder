"""End-to-end pipeline: message -> profile -> filter + retrieve -> answer."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from . import config
from .answer import SYSTEM_PROMPT, build_user_prompt, choose_follow_up, template_answer
from .data import load_schemes
from .embedder import get_embedder
from .language import detect_language
from .llm import LLMError, get_llm
from .profile import Profile, extract_profile
from .retriever import Match, Retriever

log = logging.getLogger(__name__)


@dataclass
class Reply:
    answer: str
    language: str
    profile: Profile
    matches: list[Match] = field(default_factory=list)
    follow_up: str | None = None
    used_llm: bool = False


class SchemeFinder:
    def __init__(self, data_path=None, embedder=None, llm=None, top_k: int | None = None,
                 cache_dir=config.CACHE_DIR):
        self.schemes = load_schemes(data_path or config.DATA_PATH)
        self.embedder = embedder or get_embedder(config.EMBEDDING_MODEL)
        self.llm = llm if llm is not None else get_llm()
        self.top_k = top_k or config.TOP_K
        self.retriever = Retriever(self.schemes, self.embedder, cache_dir)

    def ask(self, message: str, profile: Profile | None = None, use_filters: bool = True,
            use_hybrid: bool = True) -> Reply:
        """Answer one message. Pass the previous reply's profile to keep conversation memory."""
        language = detect_language(message)
        profile = (profile or Profile()).merge(extract_profile(message, self.llm))

        query = f"{message} {profile.as_query_text()}".strip()
        matches = self.retriever.search(query, profile, k=self.top_k,
                                        use_filters=use_filters, use_hybrid=use_hybrid)
        follow_up = choose_follow_up(matches)

        if self.llm.available and matches:
            try:
                answer = self.llm.complete(
                    SYSTEM_PROMPT, build_user_prompt(message, profile, matches, language, follow_up),
                    max_tokens=1200,
                )
                return Reply(answer, language, profile, matches, follow_up, used_llm=True)
            except LLMError as exc:
                log.warning("LLM failed (%s); using template answer.", exc)

        answer = template_answer(matches, language, follow_up)
        return Reply(answer, language, profile, matches, follow_up, used_llm=False)
