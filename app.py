"""RAGGuard — Explainable RAG with real-time hallucination detection.

Run with: streamlit run app.py
"""

import uuid
import numpy as np
import streamlit as st

from core.docx_loader import load_document
from core.chunker import chunk_document
from core.embedding import create_embeddings
from core.vector_store import VectorStore
from core.retriever import retrieve_context
from core.llm_client import generate_answer
from core import database as db
from hallucination.claim_extractor import extract_claims
from hallucination.claim_verifier import verify_claims
from hallucination.confidence_scorer import calculate_confidence, classify_risk, RISK_LABELS, RISK_COLORS
from config.settings import TOP_K_DEFAULT


st.set_page_config(page_title="RAGGuard", page_icon="🛡️", layout="wide")

db.init_db()


# ---------- Session state init (loads from SQLite on first run of the session) ----------
def _load_from_db():
    documents = {}
    active_doc_ids = set()
    for d in db.load_all_documents():
        documents[d["doc_id"]] = {"name": d["name"], "chunk_count": d["chunk_count"]}
        if d["is_active"]:
            active_doc_ids.add(d["doc_id"])

    vector_store = VectorStore()
    chunks = db.load_all_chunks()
    if chunks:
        embeddings = np.array([c["embedding"] for c in chunks])
        metadata = [
            {"doc_id": c["doc_id"], "doc_name": c["doc_name"], "chunk_idx": c["chunk_idx"], "text": c["text"]}
            for c in chunks
        ]
        vector_store.add(embeddings, metadata)

    history = db.load_all_history()
    theme = db.load_setting("theme", "dark")

    return documents, active_doc_ids, vector_store, history, theme


if "db_loaded" not in st.session_state:
    documents, active_doc_ids, vector_store, history, theme = _load_from_db()
    st.session_state.documents = documents
    st.session_state.active_doc_ids = active_doc_ids
    st.session_state.vector_store = vector_store
    st.session_state.history = history
    st.session_state.theme = theme
    st.session_state.db_loaded = True


# ---------- Theme CSS ----------
def apply_theme_css(theme: str):
    if theme == "dark":
        bg, text, card_bg, border, muted, input_bg = "#06120d", "#e8fdf3", "#0d1f17", "#1f4d38", "#7fb89e", "#0d1f17"
        accent, accent_soft = "#10b981", "#10b98122"
    else:
        bg, text, card_bg, border, muted, input_bg = "#eef3ee", "#2d3b35", "#f6f9f6", "#cdddd2", "#5f7a6c", "#f6f9f6"
        accent, accent_soft = "#059669", "#05966922"

    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {bg}; color: {text}; }}
        section[data-testid="stSidebar"] {{ background-color: {card_bg}; border-right: 1px solid {border}; }}
        .stApp, .stApp p, .stApp span, .stApp label, .stApp div, .stApp h1, .stApp h2, .stApp h3 {{ color: {text}; }}
        [data-testid="stMetricValue"] {{ color: {accent} !important; }}
        [data-testid="stMetricLabel"] {{ color: {muted} !important; }}
        .stChatMessage {{ background-color: {card_bg}; border: 1px solid {border}; border-radius: 12px; }}
        .stTextInput input, .stTextArea textarea {{
            background-color: {input_bg} !important; color: {text} !important; border: 1px solid {border} !important;
        }}
        [data-testid="stChatInput"] {{ background-color: {input_bg} !important; border: 1px solid {border} !important; }}
        [data-testid="stChatInput"] textarea {{ background-color: {input_bg} !important; color: {text} !important; }}
        [data-testid="stChatInputSubmitButton"] {{ background-color: {accent} !important; }}
        [data-testid="stFileUploaderDropzone"] {{ background-color: {input_bg} !important; border: 1px dashed {border} !important; }}
        [data-testid="stFileUploaderDropzone"] * {{ color: {muted} !important; }}
        [data-testid="stFileUploaderDropzoneInstructions"] span {{ color: {muted} !important; }}
        [data-testid="stBaseButton-secondary"] {{
            background-color: {card_bg} !important; color: {text} !important; border: 1px solid {border} !important;
        }}
        [data-testid="stBaseButton-secondary"]:hover {{
            border-color: {accent} !important; color: {accent} !important;
        }}
        [data-testid="stBaseButton-primary"] {{
            background-color: {accent} !important; border-color: {accent} !important;
        }}
        .streamlit-expanderHeader, [data-testid="stExpander"] {{
            background-color: {card_bg} !important; color: {text} !important; border: 1px solid {border} !important;
        }}
        [data-testid="stExpander"] summary {{ color: {text} !important; }}
        [data-testid="stWidgetLabel"] p {{ color: {text} !important; }}
        hr {{ border-color: {border} !important; }}
        [data-testid="stSlider"] [role="slider"] {{ background-color: {accent} !important; }}
        .stCheckbox [data-baseweb="checkbox"] svg {{ fill: {accent} !important; }}
        .rg-welcome {{
            background-color: {card_bg}; border: 1px solid {border}; border-radius: 16px;
            padding: 32px; text-align: center; margin-top: 24px;
        }}
        .rg-welcome h3 {{ color: {accent}; margin-bottom: 8px; }}
        .rg-welcome p {{ color: {muted}; }}
        .rg-feature-grid {{ display: flex; gap: 16px; justify-content: center; margin-top: 24px; flex-wrap: wrap; }}
        .rg-feature-card {{
            background-color: {bg}; border: 1px solid {border}; border-radius: 12px;
            padding: 16px 20px; min-width: 160px; text-align: left;
        }}
        .rg-feature-card .icon {{ font-size: 22px; }}
        .rg-feature-card .title {{ color: {accent}; font-weight: 600; margin-top: 8px; font-size: 14px; }}
        .rg-feature-card .desc {{ color: {muted}; font-size: 12px; margin-top: 4px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def add_document(name: str, text: str):
    chunks = chunk_document(text)
    if not chunks:
        st.error("Couldn't extract any usable text from that document.")
        return

    doc_id = str(uuid.uuid4())
    embeddings = create_embeddings(chunks)
    metadata = [
        {"doc_id": doc_id, "doc_name": name, "chunk_idx": i, "text": c}
        for i, c in enumerate(chunks)
    ]
    st.session_state.vector_store.add(embeddings, metadata)
    st.session_state.documents[doc_id] = {"name": name, "chunk_count": len(chunks)}
    st.session_state.active_doc_ids.add(doc_id)

    # Persist to SQLite
    db.save_document(doc_id, name, len(chunks), is_active=True)
    db.save_chunks(doc_id, name, chunks, embeddings)


def remove_document(doc_id: str):
    st.session_state.vector_store.remove_doc(doc_id)
    st.session_state.documents.pop(doc_id, None)
    st.session_state.active_doc_ids.discard(doc_id)
    db.delete_document(doc_id)


apply_theme_css(st.session_state.theme)


# ---------- Sidebar ----------
with st.sidebar:
    header_col1, header_col2 = st.columns([4, 1])
    with header_col1:
        st.markdown("## 🛡️ RAGGuard")
        st.caption("Explainable RAG with hallucination detection")
    with header_col2:
        toggle_icon = "🌙" if st.session_state.theme == "dark" else "☀️"
        if st.button(toggle_icon, key="theme_toggle", help="Switch theme"):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            db.save_setting("theme", st.session_state.theme)
            st.rerun()

    st.divider()
    st.markdown("### 📂 Documents")

    with st.expander("➕ Upload a document", expanded=len(st.session_state.documents) == 0):
        uploaded_file = st.file_uploader("Upload TXT, PDF, or DOCX", type=["txt", "pdf", "docx"])
        pasted_name = st.text_input("Or name a pasted document", placeholder="my-notes")
        pasted_text = st.text_area("Paste text here", height=150)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📄 Add from file", use_container_width=True, disabled=uploaded_file is None):
                try:
                    text = load_document(uploaded_file.name, uploaded_file.getvalue())
                    add_document(uploaded_file.name, text)
                    st.success(f"Added {uploaded_file.name}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to load file: {e}")
        with col2:
            if st.button("✏️ Add pasted text", use_container_width=True, disabled=not pasted_text.strip()):
                name = pasted_name.strip() or f"Untitled {len(st.session_state.documents) + 1}"
                add_document(name, pasted_text)
                st.success(f"Added {name}")
                st.rerun()

    if not st.session_state.documents:
        st.info("📭 No documents yet. Add one above to get started.")
    else:
        for doc_id, doc in list(st.session_state.documents.items()):
            is_active = doc_id in st.session_state.active_doc_ids
            cols = st.columns([4, 1, 1])
            with cols[0]:
                checked = st.checkbox(
                    f"📄 {doc['name']} ({doc['chunk_count']} chunks)",
                    value=is_active,
                    key=f"active_{doc_id}",
                )
                if checked != is_active:
                    if checked:
                        st.session_state.active_doc_ids.add(doc_id)
                    else:
                        st.session_state.active_doc_ids.discard(doc_id)
                    db.update_doc_active(doc_id, checked)
            with cols[2]:
                if st.button("🗑️", key=f"remove_{doc_id}"):
                    remove_document(doc_id)
                    st.rerun()

    st.divider()
    with st.expander("⚙️ Settings"):
        top_k = st.slider("🔍 Top-K chunks", min_value=2, max_value=10, value=TOP_K_DEFAULT)
        tone = st.radio("🎯 Answer style", ["concise", "balanced", "thorough"], index=1, horizontal=True)

    if st.session_state.history:
        st.divider()
        if st.button("🧹 Clear conversation history", use_container_width=True):
            st.session_state.history = []
            db.clear_history()
            st.rerun()


# ---------- Main dashboard ----------
st.title("🛡️ RAGGuard")
st.caption("Ask questions about your documents and see exactly which claims are verified, partially supported, or unsupported.")

active_docs = [
    (doc_id, doc) for doc_id, doc in st.session_state.documents.items()
    if doc_id in st.session_state.active_doc_ids
]
total_chunks = sum(doc["chunk_count"] for _, doc in active_docs)
last_completed = next((h for h in reversed(st.session_state.history) if h.get("status") == "done"), None)

m1, m2, m3, m4 = st.columns(4)
m1.metric("📚 Chunks", total_chunks)
m2.metric("🗂️ Sources", len(active_docs))
m3.metric("🎯 Claims", len(last_completed["verdicts"]) if last_completed else 0)
m4.metric("🛡️ Confidence", f"{last_completed['confidence']}%" if last_completed else "—")

st.divider()

if not st.session_state.history:
    st.markdown(
        """
        <div class="rg-welcome">
            <div style="font-size:40px;">🛡️</div>
            <h3>Welcome to RAGGuard</h3>
            <p>Upload a document on the left, then ask a question below. I'll answer using only
            what's in your document, and show you exactly which parts of my answer are backed up
            by the source — and which aren't. Your documents and history are saved locally and
            will still be here next time you open the app.</p>
            <div class="rg-feature-grid">
                <div class="rg-feature-card">
                    <div class="icon">📂</div>
                    <div class="title">Multi-document search</div>
                    <div class="desc">Upload TXT, PDF, or DOCX files and search across all of them at once.</div>
                </div>
                <div class="rg-feature-card">
                    <div class="icon">🔍</div>
                    <div class="title">Grounded answers</div>
                    <div class="desc">Answers are generated strictly from your retrieved document context.</div>
                </div>
                <div class="rg-feature-card">
                    <div class="icon">✅</div>
                    <div class="title">Claim verification</div>
                    <div class="desc">Every claim is checked against the source and labeled Supported, Partial, or Unsupported.</div>
                </div>
                <div class="rg-feature-card">
                    <div class="icon">💾</div>
                    <div class="title">Saved locally</div>
                    <div class="desc">Documents and conversation history persist in a local database between sessions.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

for entry in st.session_state.history:
    with st.chat_message("user", avatar="🙋"):
        st.write(entry["question"])

    with st.chat_message("assistant", avatar="🛡️"):
        if entry["status"] == "error":
            st.error(f"⚠️ {entry['error_msg']}")
            if st.button("🔄 Retry", key=f"retry_{entry['id']}"):
                st.session_state.history.remove(entry)
                db.delete_history_entry(entry["id"])
                st.session_state["_retry_question"] = entry["question"]
                st.rerun()
        elif entry["status"] == "done":
            answer = entry["answer"]
            verdicts = entry["verdicts"]

            highlighted = answer
            for v in verdicts:
                claim = v["claim"]
                if claim and claim in highlighted:
                    color = {
                        "SUPPORTED": "#10b981",
                        "PARTIALLY_SUPPORTED": "#f59e0b",
                        "NOT_SUPPORTED": "#ef4444",
                    }.get(v["verdict"], "#94a3b8")
                    highlighted = highlighted.replace(
                        claim,
                        f"<span style='background-color:{color}22; border-bottom:2px solid {color}; border-radius:2px;'>{claim}</span>",
                        1,
                    )
            st.markdown(highlighted, unsafe_allow_html=True)

            risk = entry["risk"]
            st.markdown(
                f"<div style='padding:8px 12px; border-radius:8px; background-color:{RISK_COLORS[risk]}22; "
                f"color:{RISK_COLORS[risk]}; font-weight:600; display:inline-block;'>"
                f"🛡️ {RISK_LABELS[risk]} · {entry['confidence']}% confidence</div>",
                unsafe_allow_html=True,
            )

            with st.expander("🔎 Show claim verification & sources"):
                st.markdown("**Claim verification**")
                for v in verdicts:
                    icon = {"SUPPORTED": "✅", "PARTIALLY_SUPPORTED": "⚠️", "NOT_SUPPORTED": "❌"}.get(v["verdict"], "❔")
                    st.markdown(f"{icon} **{v['claim']}**  \n_{v['reason']}_")

                st.markdown("**Source citations**")
                for i, c in enumerate(entry["citations"]):
                    st.markdown(f"📄 **Source {i + 1} — {c['doc_name']} (chunk {c['chunk_idx']})**")
                    st.text(c["text"])
                    st.markdown("---")

st.divider()

retry_question = st.session_state.pop("_retry_question", "")
question = st.chat_input("Ask a question about your documents...")
if retry_question and not question:
    question = retry_question

if question:
    if not active_docs:
        st.warning("⚠️ Select at least one document in the sidebar before asking a question.")
    else:
        entry_id = str(uuid.uuid4())
        entry = {"id": entry_id, "question": question, "status": "pending"}
        st.session_state.history.append(entry)

        try:
            with st.spinner("🔍 Retrieving relevant context..."):
                citations = retrieve_context(question, st.session_state.vector_store, k=top_k)
                if not citations:
                    raise ValueError("No content available to search.")

            with st.spinner("💬 Generating grounded answer..."):
                answer = generate_answer(question, citations, tone=tone)

            with st.spinner("🛡️ Extracting and verifying claims..."):
                claims = extract_claims(answer)
                verdicts = verify_claims(claims, citations)
                confidence = calculate_confidence(verdicts)
                risk = classify_risk(confidence)

            entry.update({
                "status": "done", "answer": answer, "citations": citations,
                "verdicts": verdicts, "confidence": confidence, "risk": risk,
            })
        except Exception as e:
            entry.update({"status": "error", "error_msg": f"Failed to process question: {e}"})

        db.save_history_entry(entry)
        st.rerun()