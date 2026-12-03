"""Deterministic eligibility engine.

Hard rules (state, age, income, ...) are checked in code, NOT by the LLM, so the
bot can never claim someone qualifies when a rule clearly says they don't.

Each rule returns PASS, FAIL or UNKNOWN (the profile lacks that fact).
Scheme status:
  - "not_eligible": at least one rule fails      -> filtered out
  - "maybe":        no failures, some facts unknown -> shown + follow-up question
  - "likely":       every checkable rule passes   -> shown (still "verify officially")
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .data import Scheme
from .profile import Profile

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"


@dataclass
class EligibilityResult:
    status: str                                       # likely | maybe | not_eligible
    passed: list[str] = field(default_factory=list)   # rule names that passed
    failed: list[str] = field(default_factory=list)
    unknown_fields: list[str] = field(default_factory=list)  # profile fields we should ask about
    conditions: list[str] = field(default_factory=list)      # free-text rules to verify manually


def _check_rules(rules: dict, scheme_state: str | None, p: Profile) -> tuple[list, list, list]:
    """Return (passed, failed, unknown_fields) for one rule set."""
    passed, failed, unknown = [], [], []

    def record(name: str, field_name: str, value, ok) -> None:
        if value is None:
            unknown.append(field_name)
        elif ok:
            passed.append(name)
        else:
            failed.append(name)

    if scheme_state and scheme_state != "ALL":
        record("state", "state", p.state, p.state == scheme_state)
    if rules.get("occupations"):
        record("occupation", "occupation", p.occupation, p.occupation in rules["occupations"])
    if rules.get("min_age") is not None:
        record("min_age", "age", p.age, p.age is not None and p.age >= rules["min_age"])
    if rules.get("max_age") is not None:
        record("max_age", "age", p.age, p.age is not None and p.age <= rules["max_age"])
    if rules.get("gender", "any") != "any":
        record("gender", "gender", p.gender, p.gender == rules["gender"])
    if rules.get("max_annual_income") is not None:
        record("income", "annual_income", p.annual_income,
               p.annual_income is not None and p.annual_income <= rules["max_annual_income"])
    if rules.get("social_categories"):
        record("social_category", "social_category", p.social_category,
               p.social_category in rules["social_categories"])
    if rules.get("requires_bpl"):
        record("bpl", "is_bpl", p.is_bpl, p.is_bpl is True)
    if rules.get("area"):
        record("area", "area", p.area, p.area == rules["area"])

    # any_of: at least ONE alternative rule set must hold (e.g. "woman OR SC/ST").
    if rules.get("any_of"):
        outcomes = [_check_rules(sub, None, p) for sub in rules["any_of"]]
        if any(not f and not u for _, f, u in outcomes):
            passed.append("any_of")
        elif all(f for _, f, _ in outcomes):
            failed.append("any_of")
        else:
            for _, f, u in outcomes:
                if not f:
                    unknown.extend(u)
    return passed, failed, unknown


def check_eligibility(scheme: Scheme, profile: Profile) -> EligibilityResult:
    passed, failed, unknown = _check_rules(scheme.eligibility, scheme.state, profile)
    unknown = list(dict.fromkeys(unknown))  # dedupe, keep order
    if failed:
        status = "not_eligible"
    elif unknown or not passed:
        # Nothing could be confirmed (e.g. PM-JAY depends on a beneficiary list),
        # so don't claim "likely".
        status = "maybe"
    else:
        status = "likely"
    return EligibilityResult(status, passed, failed, unknown, scheme.conditions)
