# 🇮🇳 Yojana Mitra · योजना मित्र

**A bilingual (Hindi + English + Hinglish) RAG assistant that helps citizens find government schemes they may be eligible for, by chatting in their own words.**

> "मैं उत्तर प्रदेश का किसान हूँ, उम्र 45 साल। कौन सी योजनाएँ मिल सकती हैं?"
> → PM-KISAN (likely eligible), with the benefit, documents, how to apply and the official link, all in Hindi.

Official portals use filter forms. Yojana Mitra adds a **conversational, voice-ready, Hindi-first** layer for people who don't use forms. It's also built so it **never claims eligibility that the rules contradict**.

---

## How it works

```
User message (Hindi / English / Hinglish, text or voice)
        │
        ├─► Language detection ─────────────────────────────┐
        ├─► Profile extraction (rules + optional LLM)        │
        │     {state, age, gender, occupation, income, ...}  │
        ▼                                                    │
  ① Eligibility engine (deterministic code, not the LLM)     │
        drops schemes whose rules the user fails             │
  ② Hybrid retrieval                                         │
        multilingual embeddings + bilingual keyword match    │
  ③ Ranking + relevance cutoff + best follow-up question    │
        ▼                                                    ▼
  Answer: LLM (Claude / Ollama) grounded in retrieved schemes, in the user's language
          or offline template answer if no LLM is configured
```

**Key design decisions**

| Decision | Why |
|---|---|
| Eligibility checked in **code**, not by the LLM | LLMs can be talked into "yes you qualify". Hard rules (age, state, income, gender, caste) are deterministic and unit-tested. |
| Three statuses: `likely` / `maybe` / `not_eligible` | Honest uncertainty. Schemes that depend on lists the bot can't see (e.g. PM-JAY) are never shown as "likely". |
| Multilingual embeddings (`bge-m3` / `multilingual-e5`) | A Hindi question can match an English description in the same vector space. |
| Hybrid search (vectors + curated keywords) | Catches exact local terms like *thela*, *beti*, *खतौनी* that embeddings can miss. |
| Follow-up question picks the **most blocking** missing fact | One question at a time, the one that settles the most schemes. |
| Works fully offline | Hashing embedder + template answers, so it's testable without internet or API keys. |
| No sensitive IDs stored | The profile lives only in the session; the bot never asks for Aadhaar or bank numbers. |

---

## Results

`python eval/run_eval.py`, on 30 hand-labelled queries (Hindi, English and Hinglish, including "trap" queries where the user is *not* eligible):

| System | Recall@5 | Hit@1 | Wrong-eligibility ↓ | Language match |
|---|---|---|---|---|
| Semantic search only | 98% | 77% | 43% | 100% |
| Hybrid (semantic + keywords) | 100% | 92% | 43% | 100% |
| **Hybrid + eligibility filter (final)** | **100%** | **96%** | **0%** | **100%** |

*Measured with the offline `hashing` embedder. Re-run with `bge-m3` on your machine and update this table.*

**Takeaways:** keyword hybrid search improves the top result (77% → 92% Hit@1), and the eligibility filter removes every unsafe recommendation (43% → 0%). The test set is small and was used for tuning, so add new unseen queries before quoting these numbers.

---

## Quick start

```bash
git clone <your-repo> && cd scheme-finder
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-full.txt                 # or requirements.txt for the light web-app-only set
cp .env.example .env                                   # add ANTHROPIC_API_KEY (optional)

python -m scheme_finder                                # terminal chat
streamlit run app_streamlit.py                         # web app
python bot_telegram.py                                 # Telegram bot (needs TELEGRAM_BOT_TOKEN)
pytest -q                                              # 20 unit tests
python eval/run_eval.py                                # evaluation report
```

**No API key?** Set `LLM_PROVIDER=none` for template answers, or install [Ollama](https://ollama.com) and set `LLM_PROVIDER=ollama` for a free local LLM.
**No internet / low RAM?** Set `EMBEDDING_MODEL=hashing`.

---

## Deploy the web app (free)

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), click **New app**, pick this repo and `app_streamlit.py`, then **Deploy**.
3. Optional, under **Advanced settings → Secrets**: `ANTHROPIC_API_KEY = "..."` for LLM answers, `EMBEDDING_MODEL = "hashing"` to skip the model download warning.

`requirements.txt` is the light set (NumPy + Streamlit) so it fits free hosting; the app then uses the offline embedder and template answers.

---

## Project structure

```
scheme_finder/
  config.py        settings from .env
  data.py          load + validate data/schemes.json
  profile.py       Hindi/English/Hinglish profile extraction (rules + LLM)
  eligibility.py   deterministic eligibility engine (likely / maybe / not_eligible)
  embedder.py      multilingual sentence-transformers + offline fallback
  retriever.py     hybrid search + eligibility filter + ranking
  answer.py        LLM prompt, follow-up questions, bilingual templates
  llm.py           Claude / Ollama / offline clients (stdlib only)
  pipeline.py      SchemeFinder.ask(): the whole flow
app_streamlit.py   web chat UI with "why these schemes?" explanations
bot_telegram.py    Telegram bot with voice notes (faster-whisper)
scripts/extract_scheme.py   official PDF → draft scheme JSON (LLM-assisted)
eval/              test set + evaluation runner
tests/             pytest suite
data/schemes.json  scheme database (16 schemes)
```

---

## ⚠️ About the data, please read

`data/schemes.json` contains **16 real schemes as seed data** (15 central and 1 Uttar Pradesh scheme). The entries were written for development and **have not yet been verified against official sources**: every entry has `"last_verified": null`. Amounts and rules change. Before anyone relies on this:

1. Open each `source_url` and check every amount, age limit and income limit.
2. Set `last_verified` to the date you checked.
3. Add schemes with `python scripts/extract_scheme.py guidelines.pdf --url <official-url>`, then **review the draft by hand**.
4. When collecting data, follow each website's terms of use and robots.txt.

The bot always tells users to confirm eligibility on the official website or at a CSC.

---

## Roadmap

- [ ] Verify all seed data; expand to 100+ schemes (all central + one full state)
- [ ] Re-run evaluation with `bge-m3`; grow the test set to 100 queries, including unseen ones
- [ ] Add a cross-encoder re-ranker and measure the gain
- [ ] WhatsApp channel
- [ ] Reply in voice (text-to-speech) for low-literacy users
- [ ] Track scheme updates and refresh `last_verified` automatically

## Tech stack

Python · sentence-transformers (bge-m3 / multilingual-e5) · NumPy · Claude API / Ollama · Streamlit · python-telegram-bot · faster-whisper · pytest
