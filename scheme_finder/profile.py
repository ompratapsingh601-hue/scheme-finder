"""Extract a citizen profile (state, age, occupation, ...) from free text.

Two extractors:
- extract_profile_rules: keyword/regex rules for Hindi, Hinglish and English.
  Always runs, works offline, easy to unit-test.
- extract_profile_llm: asks the LLM for JSON; its non-null values win.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, fields

PROFILE_FIELDS = [
    "state", "age", "gender", "occupation", "annual_income",
    "social_category", "is_bpl", "area",
]
OCCUPATIONS = [
    "farmer", "student", "street_vendor", "artisan",
    "unorganised_worker", "entrepreneur", "unemployed",
]
SOCIAL_CATEGORIES = ["SC", "ST", "OBC", "EWS", "General"]


@dataclass
class Profile:
    state: str | None = None
    age: int | None = None
    gender: str | None = None            # "female" | "male"
    occupation: str | None = None        # one of OCCUPATIONS
    annual_income: int | None = None     # rupees per year (family)
    social_category: str | None = None   # one of SOCIAL_CATEGORIES
    is_bpl: bool | None = None           # BPL / Antyodaya ration card
    area: str | None = None              # "rural" | "urban"

    def merge(self, newer: "Profile") -> "Profile":
        """Newer non-empty values override older ones (users correct themselves)."""
        merged = asdict(self)
        for key, value in asdict(newer).items():
            if value is not None:
                merged[key] = value
        return Profile(**merged)

    def known(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Profile":
        data = data or {}
        return cls(**{f.name: data.get(f.name) for f in fields(cls)})

    def as_query_text(self) -> str:
        """Short description appended to the search query, so vague questions
        like 'what can I get?' still retrieve relevant schemes."""
        parts = []
        if self.occupation:
            parts.append(self.occupation.replace("_", " "))
        if self.gender == "female":
            parts.append("woman")
        if self.state:
            parts.append(self.state)
        if self.area:
            parts.append(self.area)
        if self.social_category and self.social_category != "General":
            parts.append(self.social_category)
        if self.is_bpl:
            parts.append("poor household BPL")
        if self.age is not None:
            parts.append("senior citizen" if self.age >= 60 else f"age {self.age}")
        return " ".join(parts)


# --------------------------------------------------------------------------- #
# Rule-based extraction
# --------------------------------------------------------------------------- #

STATES: dict[str, list[str]] = {
    "Andhra Pradesh": ["andhra pradesh", "आंध्र प्रदेश"],
    "Arunachal Pradesh": ["arunachal pradesh", "अरुणाचल प्रदेश"],
    "Assam": ["assam", "असम"],
    "Bihar": ["bihar", "बिहार"],
    "Chhattisgarh": ["chhattisgarh", "छत्तीसगढ़"],
    "Goa": ["goa", "गोवा"],
    "Gujarat": ["gujarat", "गुजरात"],
    "Haryana": ["haryana", "हरियाणा"],
    "Himachal Pradesh": ["himachal pradesh", "हिमाचल प्रदेश", "हिमाचल"],
    "Jharkhand": ["jharkhand", "झारखंड"],
    "Karnataka": ["karnataka", "कर्नाटक"],
    "Kerala": ["kerala", "केरल"],
    "Madhya Pradesh": ["madhya pradesh", "मध्य प्रदेश", "मध्यप्रदेश"],
    "Maharashtra": ["maharashtra", "महाराष्ट्र"],
    "Manipur": ["manipur", "मणिपुर"],
    "Meghalaya": ["meghalaya", "मेघालय"],
    "Mizoram": ["mizoram", "मिज़ोरम", "मिजोरम"],
    "Nagaland": ["nagaland", "नागालैंड"],
    "Odisha": ["odisha", "orissa", "ओडिशा"],
    "Punjab": ["punjab", "पंजाब"],
    "Rajasthan": ["rajasthan", "राजस्थान"],
    "Sikkim": ["sikkim", "सिक्किम"],
    "Tamil Nadu": ["tamil nadu", "तमिलनाडु", "तमिल नाडु"],
    "Telangana": ["telangana", "तेलंगाना"],
    "Tripura": ["tripura", "त्रिपुरा"],
    "Uttar Pradesh": ["uttar pradesh", "उत्तर प्रदेश", "उत्तरप्रदेश", "यूपी", "u.p."],
    "Uttarakhand": ["uttarakhand", "उत्तराखंड"],
    "West Bengal": ["west bengal", "bengal", "पश्चिम बंगाल", "बंगाल"],
    "Delhi": ["delhi", "दिल्ली"],
    "Jammu and Kashmir": ["jammu and kashmir", "jammu & kashmir", "जम्मू कश्मीर", "जम्मू और कश्मीर"],
    "Ladakh": ["ladakh", "लद्दाख"],
    "Puducherry": ["puducherry", "pondicherry", "पुडुचेरी"],
    "Chandigarh": ["chandigarh", "चंडीगढ़"],
}
# Case-sensitive abbreviations (so the English word "up" doesn't match).
STATE_ABBREVIATIONS = {"UP": "Uttar Pradesh", "MP": "Madhya Pradesh"}

# Checked in order: more specific occupations first.
OCCUPATION_KEYWORDS: list[tuple[str, list[str]]] = [
    ("street_vendor", ["street vendor", "vendor", "hawker", "rehri", "thela", "ठेला", "रेहड़ी",
                       "रेहड़ी", "फेरीवाला", "पटरी", "खोमचा"]),
    ("artisan", ["artisan", "carpenter", "potter", "blacksmith", "goldsmith", "tailor", "barber",
                 "cobbler", "weaver", "mason", "कारीगर", "बढ़ई", "कुम्हार", "लोहार", "सुनार", "दर्जी",
                 "नाई", "मोची", "बुनकर", "राजमिस्त्री"]),
    ("farmer", ["farmer", "farming", "agriculture", "kisan", "kheti", "किसान", "खेती", "कृषक", "कृषि"]),
    ("student", ["student", "studying", "college", "chhatra", "padhai", "छात्र", "छात्रा", "विद्यार्थी",
                 "पढ़ाई", "पढ़ाई", "कॉलेज"]),
    ("unorganised_worker", ["labourer", "laborer", "labour", "daily wage", "worker", "mazdoor",
                            "majdoor", "मजदूर", "मज़दूर", "श्रमिक", "दिहाड़ी"]),
    ("entrepreneur", ["business", "entrepreneur", "startup", "start-up", "shop", "dukaan", "vyapar",
                      "व्यापार", "व्यवसाय", "दुकान", "उद्यमी", "धंधा", "कारोबार"]),
    ("unemployed", ["unemployed", "jobless", "berozgar", "बेरोजगार", "बेरोज़गार"]),
]

FEMALE_WORDS = ["woman", "women", "female", "lady", "widow", "pregnant", "housewife", "mother",
                "mahila", "aurat", "महिला", "औरत", "स्त्री", "विधवा", "गर्भवती", "गृहिणी"]
MALE_WORDS = ["man", "male", "purush", "पुरुष", "आदमी"]

BPL_TRUE = ["bpl", "below poverty", "antyodaya", "बीपीएल", "गरीबी रेखा", "अंत्योदय"]
BPL_FALSE = ["apl", "above poverty", "एपीएल"]
RURAL_WORDS = ["village", "rural", "gaon", "gaanv", "गाँव", "गांव", "ग्रामीण", "देहात"]
URBAN_WORDS = ["city", "urban", "town", "shehar", "शहर", "शहरी", "नगर"]
INCOME_CONTEXT = ["income", "earn", "salary", "kamai", "aay", "आय", "कमाई", "आमदनी", "तनख्वाह", "वेतन"]
MONTHLY_WORDS = ["month", "monthly", "mahina", "mahine", "महीना", "महीने", "मासिक", "/m"]


def _has_word(text: str, words: list[str]) -> bool:
    """Whole-word match for Latin words, substring match for Devanagari."""
    for w in words:
        if re.search(r"[ऀ-ॿ]", w):
            if w in text:
                return True
        elif re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text):
            return True
    return False


def _extract_state(raw: str, low: str) -> str | None:
    best: tuple[int, str] | None = None
    for state, aliases in STATES.items():
        for alias in aliases:
            if _has_word(low, [alias]) and (best is None or len(alias) > best[0]):
                best = (len(alias), state)
    if best:
        return best[1]
    for abbr, state in STATE_ABBREVIATIONS.items():
        if re.search(rf"\b{abbr}\b", raw):
            return state
    return None


CHILD_WORDS = ["daughter", "son", "child", "kid", "baby", "beti", "beta", "bachcha", "bachche",
               "बेटी", "बेटा", "बच्चा", "बच्ची", "बच्चे", "बिटिया"]


def _extract_age(low: str) -> int | None:
    """Applicant's age. Ages right after a child word ('meri beti 3 saal') are skipped."""
    patterns = [
        r"(?:age|aged|umar|umra|उम्र|उमर|आयु)\s*(?:is|of|:|-|है)?\s*(\d{1,3})",
        r"(\d{1,3})\s*(?:years?|yrs?|y/o|year-old|saal|sal|साल|वर्ष|बरस)",
    ]
    for pat in patterns:
        for m in re.finditer(pat, low):
            before = low[max(0, m.start() - 25):m.start()]
            if _has_word(before, CHILD_WORDS):
                continue
            age = int(m.group(1))
            if 0 < age < 120:
                return age
    return None


_MONEY = re.compile(
    r"(₹|rs\.?\s|inr\s|रु\.?\s?|रुपये\s)?\s*(\d+(?:[.,]\d+)*)\s*"
    r"(lakhs?|lac|लाख|thousand|हज़ार|हजार|k\b)?"
)


def _extract_income(low: str) -> int | None:
    """Find a money amount closest to an income word ('income', 'आय', ...)."""
    context_positions = [m.start() for w in INCOME_CONTEXT for m in re.finditer(re.escape(w), low)]
    if not context_positions:
        return None
    candidates = []
    for m in _MONEY.finditer(low):
        currency, number_txt, unit = m.groups()
        if not (currency or unit) and len(number_txt.replace(",", "")) < 4:
            continue  # "45" alone is more likely an age than an income
        number = float(number_txt.replace(",", ""))
        if unit and unit.startswith(("lakh", "lac", "लाख")):
            number *= 100_000
        elif unit:
            number *= 1_000
        distance = min(abs(m.start() - p) for p in context_positions)
        candidates.append((distance, number))
    if not candidates:
        return None
    number = min(candidates)[1]
    if _has_word(low, MONTHLY_WORDS):
        number *= 12
    return int(number)


def _extract_gender(low: str) -> str | None:
    if _has_word(low, FEMALE_WORDS) or re.search(r"\S+ती\s+हू[ँं]", low):
        return "female"
    if _has_word(low, MALE_WORDS) or re.search(r"\S+ता\s+हू[ँं]", low):
        return "male"
    return None


def _extract_social_category(raw: str, low: str) -> str | None:
    if "अनुसूचित जनजाति" in low or "आदिवासी" in low or re.search(r"\bST\b", raw) or "एसटी" in low:
        return "ST"
    if "अनुसूचित जाति" in low or re.search(r"\bSC\b", raw) or "एससी" in low or "dalit" in low:
        return "SC"
    if re.search(r"\bobc\b", low) or "ओबीसी" in low or "पिछड़ा वर्ग" in low:
        return "OBC"
    if re.search(r"\bews\b", low) or "ईडब्ल्यूएस" in low:
        return "EWS"
    if re.search(r"\bgeneral category\b", low) or "सामान्य वर्ग" in low:
        return "General"
    return None


def extract_profile_rules(text: str) -> Profile:
    low = text.lower()
    occupation = next((occ for occ, kws in OCCUPATION_KEYWORDS if _has_word(low, kws)), None)
    is_bpl = True if _has_word(low, BPL_TRUE) else (False if _has_word(low, BPL_FALSE) else None)
    area = "rural" if _has_word(low, RURAL_WORDS) else ("urban" if _has_word(low, URBAN_WORDS) else None)
    return Profile(
        state=_extract_state(text, low),
        age=_extract_age(low),
        gender=_extract_gender(low),
        occupation=occupation,
        annual_income=_extract_income(low),
        social_category=_extract_social_category(text, low),
        is_bpl=is_bpl,
        area=area,
    )


# --------------------------------------------------------------------------- #
# LLM-based extraction
# --------------------------------------------------------------------------- #

LLM_PROFILE_PROMPT = f"""Extract facts about the applicant from the message below.
Return ONLY a JSON object with these keys (use null when not stated - never guess):
- state: Indian state/UT name in English, e.g. "Uttar Pradesh"
- age: integer
- gender: "female" or "male"
- occupation: one of {OCCUPATIONS}
- annual_income: family income per year in rupees (integer; convert lakh/monthly)
- social_category: one of {SOCIAL_CATEGORIES}
- is_bpl: true/false (BPL or Antyodaya ration card)
- area: "rural" or "urban"

Message: """


def _clean_llm_profile(data: dict) -> Profile:
    p = Profile()
    if isinstance(data.get("state"), str) and data["state"] in STATES:
        p.state = data["state"]
    if isinstance(data.get("age"), (int, float)) and 0 < data["age"] < 120:
        p.age = int(data["age"])
    if data.get("gender") in {"female", "male"}:
        p.gender = data["gender"]
    if data.get("occupation") in OCCUPATIONS:
        p.occupation = data["occupation"]
    if isinstance(data.get("annual_income"), (int, float)) and data["annual_income"] >= 0:
        p.annual_income = int(data["annual_income"])
    if data.get("social_category") in SOCIAL_CATEGORIES:
        p.social_category = data["social_category"]
    if isinstance(data.get("is_bpl"), bool):
        p.is_bpl = data["is_bpl"]
    if data.get("area") in {"rural", "urban"}:
        p.area = data["area"]
    return p


def extract_profile_llm(text: str, llm) -> Profile:
    raw = llm.complete(system="You extract structured data. Reply with JSON only.",
                       user=LLM_PROFILE_PROMPT + text, max_tokens=300)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return Profile()
    try:
        return _clean_llm_profile(json.loads(match.group(0)))
    except json.JSONDecodeError:
        return Profile()


def extract_profile(text: str, llm=None) -> Profile:
    profile = extract_profile_rules(text)
    if llm is not None and getattr(llm, "available", False):
        try:
            profile = profile.merge(extract_profile_llm(text, llm))
        except Exception:  # never let the LLM break the pipeline
            pass
    return profile
