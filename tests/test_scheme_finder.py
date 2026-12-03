"""Run with:  pytest -q   (uses the offline embedder, no internet or API key needed)"""
import pytest

from scheme_finder import Profile, SchemeFinder
from scheme_finder.data import Scheme, load_schemes
from scheme_finder.config import DATA_PATH
from scheme_finder.eligibility import check_eligibility
from scheme_finder.embedder import HashingEmbedder
from scheme_finder.language import detect_language
from scheme_finder.llm import NoLLM
from scheme_finder.profile import extract_profile_rules


@pytest.fixture(scope="module")
def finder():
    return SchemeFinder(embedder=HashingEmbedder(), llm=NoLLM(), cache_dir=None)


@pytest.fixture(scope="module")
def schemes():
    return {s.id: s for s in load_schemes(DATA_PATH)}


# ---------------- language ----------------
@pytest.mark.parametrize("text,lang", [
    ("मैं किसान हूँ", "hi"),
    ("I am a farmer from Bihar", "en"),
    ("main kisan hu, kya yojana milegi", "hinglish"),
    ("These schemes may be useful: Pradhan Mantri Kisan Samman Nidhi Yojana gives money", "en"),
])
def test_detect_language(text, lang):
    assert detect_language(text) == lang


# ---------------- profile extraction ----------------
def test_profile_hindi():
    p = extract_profile_rules("मैं उत्तर प्रदेश का किसान हूँ, उम्र 45 साल, गाँव में रहता हूँ")
    assert (p.state, p.occupation, p.age, p.area, p.gender) == ("Uttar Pradesh", "farmer", 45, "rural", "male")


def test_profile_english_income_and_category():
    p = extract_profile_rules("I am an SC student, family income is 1.5 lakh per year")
    assert p.occupation == "student" and p.social_category == "SC" and p.annual_income == 150_000


def test_profile_monthly_income():
    assert extract_profile_rules("my monthly income is 12,000").annual_income == 144_000


def test_profile_female_verb_form():
    assert extract_profile_rules("मैं सिलाई का काम करती हूँ").gender == "female"


def test_child_age_is_not_applicant_age():
    assert extract_profile_rules("meri beti 3 saal ki hai").age is None


def test_up_abbreviation_but_not_english_word_up():
    assert extract_profile_rules("I live in UP").state == "Uttar Pradesh"
    assert extract_profile_rules("I want to set up a shop").state is None


def test_profile_merge_keeps_old_and_updates_new():
    merged = Profile(state="Bihar", age=30).merge(Profile(age=31, occupation="farmer"))
    assert (merged.state, merged.age, merged.occupation) == ("Bihar", 31, "farmer")


# ---------------- eligibility engine ----------------
def test_eligibility_statuses(schemes):
    apy = schemes["apy"]
    assert check_eligibility(apy, Profile(age=30)).status == "likely"
    assert check_eligibility(apy, Profile(age=55)).status == "not_eligible"
    assert check_eligibility(apy, Profile()).status == "maybe"


def test_any_of_rule(schemes):
    standup = schemes["standup-india"]
    base = dict(occupation="entrepreneur", age=35)
    assert check_eligibility(standup, Profile(gender="female", **base)).status == "likely"
    assert check_eligibility(standup, Profile(gender="male", social_category="SC", **base)).status == "likely"
    assert check_eligibility(standup, Profile(gender="male", social_category="General", **base)).status == "not_eligible"
    assert "social_category" in check_eligibility(standup, Profile(gender="male", **base)).unknown_fields


def test_state_scheme_only_for_that_state(schemes):
    ksy = schemes["up-kanya-sumangala"]
    assert check_eligibility(ksy, Profile(state="Bihar")).status == "not_eligible"


def test_scheme_without_checkable_rules_is_never_likely(schemes):
    assert check_eligibility(schemes["pmjay"], Profile(age=40, state="Bihar")).status == "maybe"


# ---------------- end-to-end ----------------
def test_hindi_farmer_gets_pm_kisan_in_hindi(finder):
    reply = finder.ask("मैं उत्तर प्रदेश का किसान हूँ, उम्र 45 साल")
    assert reply.matches[0].scheme.id == "pm-kisan"
    assert reply.language == "hi" and detect_language(reply.answer) == "hi"
    assert "pmkisan.gov.in" in reply.answer


def test_man_never_offered_ujjwala(finder):
    reply = finder.ask("I am a 35 year old man with a BPL card, need an LPG connection")
    assert "pmuy" not in [m.scheme.id for m in reply.matches]


def test_conversation_memory_and_follow_up(finder):
    first = finder.ask("I want a business loan")
    assert first.follow_up is not None
    second = finder.ask("I am a 30 year old woman", first.profile)
    assert second.profile.gender == "female" and second.profile.age == 30
    assert second.profile.occupation == "entrepreneur"  # remembered from turn 1


def test_every_answer_has_disclaimer(finder):
    assert "official website" in finder.ask("pension for a 25 year old").answer


def test_scheme_data_is_valid(schemes):
    for s in schemes.values():
        assert isinstance(s, Scheme)
        assert s.source_url.startswith("https://")
        assert s.name_hi and s.benefits_hi and s.how_to_apply_hi, f"{s.id} is missing Hindi text"
