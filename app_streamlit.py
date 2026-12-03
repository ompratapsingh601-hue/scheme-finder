"""Web chat UI:  streamlit run app_streamlit.py"""
from __future__ import annotations

import streamlit as st

from scheme_finder import Profile, SchemeFinder
from scheme_finder.profile import PROFILE_FIELDS

st.set_page_config(page_title="Yojana Mitra | योजना मित्र", page_icon="🇮🇳", layout="centered")

FIELD_LABELS = {
    "state": "State / राज्य", "age": "Age / उम्र", "gender": "Gender / लिंग",
    "occupation": "Work / काम", "annual_income": "Yearly income / सालाना आय",
    "social_category": "Category / वर्ग", "is_bpl": "BPL card", "area": "Village or city / गाँव या शहर",
}
STATUS_BADGE = {"likely": "🟢 likely", "maybe": "🟡 check", "not_eligible": "🔴 no"}
EXAMPLES = [
    "मैं उत्तर प्रदेश का किसान हूँ, उम्र 45 साल। कौन सी योजनाएँ मिल सकती हैं?",
    "I'm a 28-year-old woman from Bihar with a BPL card. Any schemes for me?",
    "Delhi me thela lagata hu, loan chahiye",
]


@st.cache_resource(show_spinner="Loading scheme database and embedding model...")
def get_finder() -> SchemeFinder:
    return SchemeFinder()


finder = get_finder()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.profile = Profile()

# ---------------- Sidebar: what the bot has understood ----------------
with st.sidebar:
    st.header("Your details / आपकी जानकारी")
    st.caption("Understood from the conversation. Nothing is stored after you close the page.")
    known = st.session_state.profile.to_dict()
    for f in PROFILE_FIELDS:
        value = known.get(f)
        st.markdown(f"**{FIELD_LABELS[f]}:** {value if value is not None else '—'}")
    if st.button("🔄 Start over / फिर से शुरू करें", use_container_width=True):
        st.session_state.messages = []
        st.session_state.profile = Profile()
        st.rerun()
    st.divider()
    st.caption(f"Embedder: `{finder.embedder.name}`  \nLLM: `{finder.llm.name}`  \nSchemes: {len(finder.schemes)}")

# ---------------- Main chat ----------------
st.title("🇮🇳 Yojana Mitra · योजना मित्र")
st.write("Ask in **Hindi or English** which government schemes you may be eligible for. "
         "हिंदी या अंग्रेज़ी में पूछें कि आपको कौन सी सरकारी योजनाएँ मिल सकती हैं।")

if not st.session_state.messages:
    st.caption("Try an example / उदाहरण आज़माएँ:")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, use_container_width=True):
            st.session_state.pending = example
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("matches"):
            with st.expander("Why these schemes? / ये योजनाएँ क्यों?"):
                for m in msg["matches"]:
                    st.markdown(f"- **{m['name']}** - {STATUS_BADGE[m['status']]} · "
                                f"rules met: {', '.join(m['passed']) or 'none checked'} · "
                                f"similarity {m['similarity']:.2f}")

prompt = st.chat_input("Type your question... / अपना सवाल लिखें...") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching schemes... / योजनाएँ खोज रहे हैं..."):
            reply = finder.ask(prompt, st.session_state.profile)
        st.markdown(reply.answer)
    st.session_state.profile = reply.profile
    st.session_state.messages.append({
        "role": "assistant", "content": reply.answer,
        "matches": [{"name": m.scheme.name, "status": m.eligibility.status,
                     "passed": m.eligibility.passed, "similarity": m.similarity} for m in reply.matches],
    })
    st.rerun()
