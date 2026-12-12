import json
import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import diffcore

load_dotenv()
st.set_page_config(page_title="Semantic Diff", page_icon="🔍", layout="wide")
SAMPLE_DIR = Path(__file__).parent / "sample"
ICONS = {"stricter": "🔴", "relaxed": "🟢", "neutral": "🟡", "cosmetic": "⚪", "unclear": "❔"}


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def load_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


st.title("🔍 Semantic Diff")
st.caption("Upload an old and a new version of a document and see what changed in meaning, not just in words.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password")
    model = st.text_input("Model", value=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"))
    max_calls = st.slider("Max LLM calls per comparison", 5, 150, 40)
    min_sim = st.slider("Clause matching threshold", 0.30, 0.90, 0.55, 0.05)
    use_sample = st.checkbox("Use built-in sample documents")

old_doc = new_doc = None
if use_sample:
    old_doc = ("old_policy.txt", (SAMPLE_DIR / "old_policy.txt").read_bytes())
    new_doc = ("new_policy.txt", (SAMPLE_DIR / "new_policy.txt").read_bytes())
    st.info("Using the sample documents (a made-up student loan policy, old vs new).")
else:
    col1, col2 = st.columns(2)
    old_file = col1.file_uploader("OLD version", type=["pdf", "txt"])
    new_file = col2.file_uploader("NEW version", type=["pdf", "txt"])
    if old_file and new_file:
        old_doc = (old_file.name, old_file.getvalue())
        new_doc = (new_file.name, new_file.getvalue())

if st.button("Compare", type="primary", disabled=not (old_doc and new_doc)):
    if not api_key:
        st.error("Add your Groq API key in the sidebar or in the .env file.")
        st.stop()
    from groq import Groq

    client = Groq(api_key=api_key)
    embedder = load_embedder()

    old_chunks = diffcore.split_into_chunks(diffcore.read_document(old_doc[1], old_doc[0]))
    new_chunks = diffcore.split_into_chunks(diffcore.read_document(new_doc[1], new_doc[0]))
    if not old_chunks or not new_chunks:
        st.error("Could not read any text from one of the files (scanned PDFs are not supported).")
        st.stop()

    changes, unchanged = diffcore.align_documents(old_chunks, new_chunks, embedder, min_sim=min_sim)
    bar = st.progress(0.0, text="Analysing changes with the LLM...")
    diffcore.explain_changes(
        changes, client, model, max_calls=max_calls,
        progress=lambda n, total: bar.progress(n / max(total, 1), text=f"Analysing change {n}/{total}"),
    )
    bar.empty()
    st.session_state["result"] = {
        "changes": changes,
        "unchanged": unchanged,
        "n_old": len(old_chunks),
        "n_new": len(new_chunks),
    }

result = st.session_state.get("result")
if result:
    changes = result["changes"]
    cosmetic = sum(c.impact == "cosmetic" for c in changes)

    m = st.columns(5)
    m[0].metric("Modified", sum(c.kind == "modified" for c in changes))
    m[1].metric("Added", sum(c.kind == "added" for c in changes))
    m[2].metric("Removed", sum(c.kind == "removed" for c in changes))
    m[3].metric("Unchanged", result["unchanged"])
    m[4].metric("Wording only", cosmetic)

    show_cosmetic = st.checkbox("Show wording-only (cosmetic) changes", value=False)
    impacts = st.multiselect("Filter by impact", list(ICONS), default=list(ICONS))
    visible = [c for c in changes if c.impact in impacts and (show_cosmetic or c.impact != "cosmetic")]

    df = pd.DataFrame(
        [
            {
                "Kind": c.kind,
                "Impact": f"{ICONS.get(c.impact, '')} {c.impact}",
                "Summary": c.summary,
                "Details": "; ".join(c.details),
            }
            for c in visible
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button("Download CSV", df.to_csv(index=False), "changes.csv", "text/csv")
    d2.download_button(
        "Download full JSON", json.dumps([asdict(c) for c in visible], indent=2), "changes.json", "application/json"
    )

    st.subheader("Side-by-side")
    for c in visible:
        label = f"{ICONS.get(c.impact, '')} {c.kind.upper()} — {c.summary[:100]}"
        with st.expander(label):
            left, right = st.columns(2)
            left.markdown("**Old**")
            left.write(c.old_text or "—")
            right.markdown("**New**")
            right.write(c.new_text or "—")
            if c.details:
                st.markdown("\n".join(f"- {d}" for d in c.details))
