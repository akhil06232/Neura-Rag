from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import DATA_DIR, INDEX_DIR, TOP_K
from rag.chain import retrieve
from rag.ingest import build_index, load_index

st.set_page_config(page_title="Neuro-RAG", page_icon=":brain:", layout="wide")
st.title("Neuro-RAG — Private On-Device Document Assistant")
st.caption("MiniLM embeddings · FAISS · 100% local · retrieval-only mode")


@st.cache_resource(show_spinner="Loading FAISS index…")
def _warm_index():
    return load_index()


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload PDFs", type=["pdf"], accept_multiple_files=True
    )
    if uploads and st.button("Ingest & build index", type="primary"):
        saved = []
        for up in uploads:
            dest = DATA_DIR / up.name
            dest.write_bytes(up.read())
            saved.append(dest)
        with st.spinner(f"Indexing {len(saved)} file(s)…"):
            build_index(saved)
        st.cache_resource.clear()
        st.success(f"Indexed {len(saved)} PDF(s).")

    st.divider()
    st.subheader("Status")
    existing = sorted(DATA_DIR.glob("*.pdf"))
    st.write(f"PDFs in `data/`: **{len(existing)}**")
    st.write(f"Index built: **{(INDEX_DIR / 'index.faiss').exists()}**")

    st.divider()
    k = st.slider("Top-K retrieved chunks", 1, 10, TOP_K)


query = st.chat_input("Search your documents…")

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for s in msg.get("sources", []):
            page = f" p.{s.page+1}" if s.page is not None else ""
            with st.expander(f"{s.source}{page} — score {s.score:.3f}"):
                st.write(s.text)

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    vs = _warm_index()
    if vs is None:
        with st.chat_message("assistant"):
            st.error("No index found. Upload PDFs in the sidebar and click *Ingest*.")
        st.stop()

    with st.chat_message("assistant"):
        docs, retr_ms = retrieve(vs, query, k=k)
        st.markdown(f"**Top {len(docs)} chunks** — retrieved in `{retr_ms:.0f} ms`")
        for i, s in enumerate(docs, 1):
            page = f" p.{s.page+1}" if s.page is not None else ""
            with st.expander(f"[{i}] {s.source}{page} — similarity {s.score:.3f}"):
                st.write(s.text)

    st.session_state.history.append(
        {
            "role": "assistant",
            "content": f"**Top {len(docs)} chunks** — retrieved in `{retr_ms:.0f} ms`",
            "sources": docs,
        }
    )
