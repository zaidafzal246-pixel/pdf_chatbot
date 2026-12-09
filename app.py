import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import rag  # noqa: E402  (after load_dotenv so env vars are available)

st.set_page_config(page_title="PDF Chat (RAG)", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDFs")

# ---------------- sidebar: upload & manage ----------------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Process uploaded files", disabled=not files, type="primary"):
        for f in files:
            bar = st.progress(0.0, text=f"Indexing {f.name}...")
            try:
                n = rag.ingest_pdf(f.name, f.getvalue(), progress=lambda p: bar.progress(p))
                bar.empty()
                st.success(f"{f.name}: {n} chunks indexed")
            except Exception as e:
                bar.empty()
                st.error(f"{f.name}: {e}")

    try:
        docs = rag.list_documents()
    except Exception as e:
        st.error(f"Could not reach vector DB: {e}")
        docs = []

    selected = st.multiselect("Search in", docs, default=docs)
    to_delete = st.selectbox("Delete a document", ["—"] + docs)
    if to_delete != "—" and st.button("Delete"):
        rag.delete_document(to_delete)
        st.rerun()

# ---------------- chat ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['filename']} — page {s['page']}**")
            st.caption(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if q := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        if not selected:
            reply, sources = "Please upload and select at least one PDF first.", []
            st.markdown(reply)
        else:
            with st.spinner("Searching documents..."):
                try:
                    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
                    reply, hits = rag.answer(q, selected, history)
                    sources = [h.payload for h in hits]
                except Exception as e:
                    reply, sources = f"Error: {e}", []
            st.markdown(reply)
            if sources:
                show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources})
