"""Online demo of Behörden-Bot (Streamlit Community Cloud).

Runs everything in one app: no FastAPI, a hosted LLM (Groq) and a small
embedding model, with the index built from data/chunks.jsonl at startup.
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import streamlit as st  # noqa: E402

# Copy settings from Streamlit's secrets (GROQ_API_KEY, and optionally GROQ_MODEL,
# USE_RERANKER, ...) into environment variables, where the rest of the code reads them.
try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ[key] = value
except Exception:
    pass  # no secrets file: settings can also come from normal environment variables

# Demo-mode defaults. They only apply if not set already.
os.environ.setdefault("LLM_BACKEND", "groq")
os.environ.setdefault("EMBED_MODEL", "intfloat/multilingual-e5-small")
os.environ.setdefault("INDEX_MODE", "memory")

from generator import BusyError, answer  # noqa: E402
from retriever import Retriever  # noqa: E402

st.set_page_config(page_title="Behörden-Bot", page_icon="🇩🇪")
st.title("Behörden-Bot")
st.caption("Questions about German bureaucracy, answered from official sources (German or English). "
           "Not legal advice: always confirm with the responsible office. "
           "Demo version: questions are sent to a hosted language model.")


@st.cache_resource(show_spinner="Loading models and building the index (the first start takes a minute or two)...")
def get_retriever():
    return Retriever(data_dir=ROOT / "data")


if not os.getenv("GROQ_API_KEY"):
    st.error("No GROQ_API_KEY found. Add it under the app's Settings → Secrets.")
    st.stop()

retriever = get_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("e.g. How do I register my address in Berlin?", max_chars=500):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching official sources..."):
                chunks = retriever.search(question, k=5)
                text, sources = answer(question, chunks)
        except BusyError:
            st.warning("The demo is busy right now (free usage limit reached). Please try again in a minute.")
            st.stop()
        except Exception as e:
            st.error(f"Something went wrong: {type(e).__name__}. Please try again.")
            st.stop()

        if sources:
            by_url = {}
            for s in sources:
                entry = by_url.setdefault(s["url"], {"title": s["title"], "nums": []})
                entry["nums"].append(s["n"])
            lines = [f"- [{', '.join(map(str, v['nums']))}] [{v['title']}]({url})"
                     for url, v in by_url.items()]
            text += "\n\n**Sources**\n\n" + "\n".join(lines)
        st.markdown(text)
    st.session_state.messages.append({"role": "assistant", "content": text})