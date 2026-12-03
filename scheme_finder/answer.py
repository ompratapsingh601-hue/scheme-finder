"""Turn retrieved schemes into a reply: LLM-written if available, template otherwise."""
from __future__ import annotations

import json

from .profile import Profile
from .retriever import Match

FOLLOW_UP_QUESTIONS = {
    "state": {"en": "Which state do you live in?",
              "hi": "आप किस राज्य में रहते/रहती हैं?"},
    "occupation": {"en": "What work do you do (for example farming, business, studies, daily-wage work)?",
                   "hi": "आप क्या काम करते/करती हैं (जैसे खेती, व्यापार, पढ़ाई, मज़दूरी)?"},
    "age": {"en": "How old are you (or the person applying)?",
            "hi": "आपकी (या आवेदक की) उम्र कितनी है?"},
    "annual_income": {"en": "Roughly what is your family's yearly income?",
                      "hi": "आपके परिवार की सालाना आय लगभग कितनी है?"},
    "gender": {"en": "Is the applicant a woman or a man?",
               "hi": "आवेदक महिला हैं या पुरुष?"},
    "social_category": {"en": "Which category do you belong to: SC, ST, OBC, EWS or General?",
                        "hi": "आप किस वर्ग से हैं: SC, ST, OBC, EWS या सामान्य?"},
    "is_bpl": {"en": "Does your family have a BPL or Antyodaya ration card?",
               "hi": "क्या आपके परिवार के पास BPL या अंत्योदय राशन कार्ड है?"},
    "area": {"en": "Do you live in a village or a city?",
             "hi": "आप गाँव में रहते हैं या शहर में?"},
}

DOCUMENTS_HI = {
    "Aadhaar": "आधार कार्ड", "Bank account": "बैंक खाता", "Land records": "ज़मीन के कागज़ात (खतौनी)",
    "Income certificate": "आय प्रमाण पत्र", "Caste certificate": "जाति प्रमाण पत्र",
    "Ration card": "राशन कार्ड", "Birth certificate": "जन्म प्रमाण पत्र", "Mobile number": "मोबाइल नंबर",
    "Passport-size photo": "पासपोर्ट साइज़ फोटो", "Residence certificate": "निवास प्रमाण पत्र",
    "Business plan": "व्यवसाय योजना", "Mark sheets": "अंक पत्र", "Admission proof": "प्रवेश प्रमाण",
    "Vending certificate or recommendation letter": "वेंडिंग प्रमाण पत्र या सिफारिश पत्र",
    "MCP card (pregnancy registration)": "MCP कार्ड (गर्भावस्था पंजीकरण)",
    "Proof of trade/occupation": "काम/पेशे का प्रमाण", "Parent's ID proof": "माता-पिता का पहचान पत्र",
}

STATUS_LABEL = {
    "likely": {"en": "likely eligible", "hi": "पात्र होने की संभावना"},
    "maybe": {"en": "may be eligible - check the conditions", "hi": "पात्र हो सकते हैं - शर्तें जाँचें"},
    "not_eligible": {"en": "rules don't match", "hi": "नियम मेल नहीं खाते"},
}

DISCLAIMER = {
    "en": "Please confirm final eligibility on the official website or at your nearest CSC before applying.",
    "hi": "आवेदन से पहले अंतिम पात्रता आधिकारिक वेबसाइट या नज़दीकी CSC केंद्र पर ज़रूर जाँच लें।",
}


def choose_follow_up(matches: list[Match]) -> str | None:
    """Ask about the missing fact that blocks the most (and highest-ranked) schemes."""
    weights: dict[str, float] = {}
    for rank, m in enumerate(matches):
        for f in m.eligibility.unknown_fields:
            weights[f] = weights.get(f, 0.0) + 1.0 / (rank + 1)
    return max(weights, key=weights.get) if weights else None


# --------------------------------------------------------------------------- #
# LLM answer
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """You are "Yojana Mitra", a friendly assistant that helps Indian citizens find
government schemes. Follow these rules strictly:
1. Use ONLY the schemes in CONTEXT. Never invent schemes, amounts, dates or rules.
2. Reply in the language given in REPLY_LANGUAGE ("hi" = simple Hindi in Devanagari,
   "hinglish" = Hindi written in Roman script, "en" = simple English). Use short sentences.
3. For each scheme (max 4, most relevant first) give: name, what the person gets,
   why it may fit them, documents needed, how to apply, and the official link.
4. Respect each scheme's "status": never call a "maybe" scheme certain. Mention any
   "conditions_to_verify" briefly.
5. If FOLLOW_UP_QUESTION is given, end by asking that one question, written in REPLY_LANGUAGE.
6. Always end with a one-line reminder to verify on the official website/CSC.
7. Never ask for Aadhaar numbers, bank details or other sensitive IDs."""


def build_context(matches: list[Match]) -> list[dict]:
    return [{
        "id": m.scheme.id,
        "name": m.scheme.name,
        "name_hi": m.scheme.name_hi,
        "status": m.eligibility.status,
        "benefits": m.scheme.benefits,
        "documents": m.scheme.documents,
        "how_to_apply": m.scheme.how_to_apply,
        "conditions_to_verify": m.eligibility.conditions,
        "official_link": m.scheme.source_url,
    } for m in matches]


def build_user_prompt(question: str, profile: Profile, matches: list[Match],
                      language: str, follow_up: str | None) -> str:
    follow_up_text = FOLLOW_UP_QUESTIONS[follow_up]["hi" if language == "hi" else "en"] if follow_up else ""
    return (
        f"REPLY_LANGUAGE: {language}\n"
        f"USER_PROFILE (known facts): {json.dumps(profile.known(), ensure_ascii=False)}\n"
        f"FOLLOW_UP_QUESTION: {follow_up_text or 'none'}\n"
        f"CONTEXT:\n{json.dumps(build_context(matches), ensure_ascii=False, indent=1)}\n\n"
        f"USER_MESSAGE: {question}"
    )


# --------------------------------------------------------------------------- #
# Template answer (offline fallback)
# --------------------------------------------------------------------------- #

def template_answer(matches: list[Match], language: str, follow_up: str | None) -> str:
    lang = "hi" if language == "hi" else "en"  # Hinglish falls back to English templates
    if not matches:
        return ("माफ़ कीजिए, आपकी जानकारी से मेल खाती कोई योजना नहीं मिली। अपना राज्य, काम और उम्र बताकर फिर पूछें।"
                if lang == "hi" else
                "Sorry, I couldn't find a matching scheme. Try telling me your state, work and age.")

    lines = ["आपके लिए ये योजनाएँ उपयोगी हो सकती हैं:" if lang == "hi"
             else "These schemes may be useful for you:", ""]
    for i, m in enumerate(matches[:4], 1):
        s = m.scheme
        name = (s.name_hi or s.name) if lang == "hi" else s.name
        benefits = (s.benefits_hi or s.benefits) if lang == "hi" else s.benefits
        how = (s.how_to_apply_hi or s.how_to_apply) if lang == "hi" else s.how_to_apply
        docs = [DOCUMENTS_HI.get(d, d) for d in s.documents] if lang == "hi" else s.documents
        labels = {
            "en": ("Benefit", "Documents", "How to apply", "Official link", "Also check"),
            "hi": ("लाभ", "ज़रूरी कागज़ात", "आवेदन कैसे करें", "आधिकारिक लिंक", "यह भी जाँचें"),
        }[lang]
        lines.append(f"{i}. **{name}** ({STATUS_LABEL[m.eligibility.status][lang]})")
        lines.append(f"   - {labels[0]}: {benefits}")
        lines.append(f"   - {labels[1]}: {', '.join(docs)}")
        lines.append(f"   - {labels[2]}: {how}")
        lines.append(f"   - {labels[3]}: {s.source_url}")
        if m.eligibility.conditions and lang == "en":
            lines.append(f"   - {labels[4]}: {'; '.join(m.eligibility.conditions)}")
        lines.append("")
    if follow_up:
        lines.append(("❓ " + FOLLOW_UP_QUESTIONS[follow_up][lang]))
        lines.append("")
    lines.append("ℹ️ " + DISCLAIMER[lang])
    return "\n".join(lines)
