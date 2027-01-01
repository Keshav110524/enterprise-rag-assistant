import os
import json
import streamlit as st
from ingest import run_ingestion, DATA_DIR, VECTORSTORE_DIR
from rag_engine import RAGEngine

st.set_page_config(
    page_title="Enterprise Policy RAG Assistant",
    page_icon="🛡️",
    layout="wide",
)

# Support both local .env and Streamlit Community Cloud secrets
try:
    if not os.getenv("GEMINI_API_KEY") and "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    if not os.getenv("GEMINI_MODEL") and "GEMINI_MODEL" in st.secrets:
        os.environ["GEMINI_MODEL"] = st.secrets["GEMINI_MODEL"]
except Exception:
    pass


def ensure_vectorstore_ready():
    index_path = os.path.join(VECTORSTORE_DIR, "faiss.index")
    chunks_path = os.path.join(VECTORSTORE_DIR, "chunks.json")
    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        os.makedirs(DATA_DIR, exist_ok=True)
        pdfs = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
        if not pdfs:
            from create_sample_docs import create_pdf, aml_pages, card_pages
            create_pdf(
                "AML_Transaction_Monitoring_Policy.pdf",
                "Global AML & Transaction Monitoring Policy",
                aml_pages,
            )
            create_pdf(
                "Corporate_Card_Risk_Policy.pdf",
                "Corporate Card Risk, Expense & Governance Policy",
                card_pages,
            )
        run_ingestion()


@st.cache_resource(show_spinner="Loading embedding model & FAISS vector index...")
def load_engine():
    ensure_vectorstore_ready()
    return RAGEngine()


engine = load_engine()

# --- SIDEBAR ---
with st.sidebar:
    st.header("Document Knowledge Base")

    indexed_files = sorted({c["source"] for c in engine.chunks})
    st.caption(f"**Indexed PDFs:** {len(indexed_files)} | **Total Chunks:** {len(engine.chunks)}")
    for fname in indexed_files:
        st.markdown(f"- `{fname}`")

    st.divider()
    st.subheader("Upload New Policy PDFs")
    uploaded_files = st.file_uploader(
        "Add PDF documents to index",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Re-Index PDFs", use_container_width=True):
        os.makedirs(DATA_DIR, exist_ok=True)
        for uf in uploaded_files:
            save_path = os.path.join(DATA_DIR, uf.name)
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())
        with st.spinner("Chunking, embedding & rebuilding FAISS index..."):
            run_ingestion()
            engine.reload_index()
        st.success(f"Indexed {len(uploaded_files)} new PDF(s)! Total chunks: {len(engine.chunks)}")
        st.rerun()

    st.divider()
    st.subheader("Retrieval & Guardrail Settings")
    top_k = st.slider("Top-K Retrieved Chunks", min_value=2, max_value=6, value=4, step=1)
    min_score = st.slider(
        "Min Cosine Similarity (Guardrail 1)",
        min_value=0.10,
        max_value=0.60,
        value=0.25,
        step=0.05,
        help="If top retrieved chunk falls below this score, the system abstains before calling the LLM.",
    )
    engine.min_score = min_score

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN HEADER ---
st.title("Enterprise Policy & Compliance RAG Assistant")
st.caption(
    "Grounded Q&A with inline page citations, 2-layer anti-hallucination guardrails, "
    "local MiniLM embeddings + FAISS vector search, and Gemini generation."
)

tab_chat, tab_eval = st.tabs(["Policy Q&A Chat", "Evaluation Dashboard"])

# --- TAB 1: CHAT ---
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Quick-click sample prompts
    st.markdown("**Try a quick test question:**")
    sample_prompts = [
        "Within how many days must a SAR be filed with the FIU?",
        "What is the Manager corporate card limit and can they buy crypto?",
        "What is the WFH internet reimbursement policy? (Guardrail Test)",
    ]
    cols = st.columns(len(sample_prompts))
    selected_prompt = None
    for col, prompt_text in zip(cols, sample_prompts):
        if col.button(prompt_text, use_container_width=True):
            selected_prompt = prompt_text.replace(" (Guardrail Test)", "")

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                meta = msg["meta"]
                status_label = "Abstained (Guardrail Triggered)" if meta["abstained"] else "Grounded Answer"
                st.caption(
                    f"Status: **{status_label}** | "
                    f"Retrieval: `{meta['retrieval_ms']} ms` | "
                    f"Generation: `{meta['generation_ms']} ms` | "
                    f"Total: `{meta['total_ms']} ms`"
                )
                with st.expander("View Retrieved Source Chunks & Similarity Scores"):
                    for i, src in enumerate(meta["sources"], start=1):
                        st.markdown(
                            f"**#{i} — `{src['source']}` (Page {src['page']})** "
                            f"| Cosine Similarity: `{src['score']}`"
                        )
                        st.info(src["text"])

    user_input = st.chat_input("Ask a question about AML or Corporate Card policies...")
    query = selected_prompt or user_input

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant policy chunks & generating grounded answer..."):
                res = engine.answer(query, top_k=top_k)

            st.markdown(res["answer"])
            status_label = "Abstained (Guardrail Triggered)" if res["abstained"] else "Grounded Answer"
            st.caption(
                f"Status: **{status_label}** | "
                f"Retrieval: `{res['retrieval_ms']} ms` | "
                f"Generation: `{res['generation_ms']} ms` | "
                f"Total: `{res['total_ms']} ms`"
            )
            with st.expander("View Retrieved Source Chunks & Similarity Scores"):
                for i, src in enumerate(res["sources"], start=1):
                    st.markdown(
                        f"**#{i} — `{src['source']}` (Page {src['page']})** "
                        f"| Cosine Similarity: `{src['score']}`"
                    )
                    st.info(src["text"])

        st.session_state.messages.append({
            "role": "assistant",
            "content": res["answer"],
            "meta": {
                "abstained": res["abstained"],
                "retrieval_ms": res["retrieval_ms"],
                "generation_ms": res["generation_ms"],
                "total_ms": res["total_ms"],
                "sources": res["sources"],
            },
        })

# --- TAB 2: EVALUATION DASHBOARD ---
with tab_eval:
    st.subheader("Automated RAG Evaluation Scorecard")
    report_path = "eval_report.json"

    if not os.path.exists(report_path):
        st.warning("No evaluation report found yet. Run `python evaluate.py` in your terminal to generate `eval_report.json`.")
    else:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        s = report["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieval Hit Rate @4", f"{s['retrieval_hit_rate_pct']}%")
        c2.metric("Fact Accuracy", f"{s['fact_accuracy_pct']}%")
        c3.metric("Citation Compliance", f"{s['citation_compliance_pct']}%")
        c4.metric("Out-of-Scope Guardrail", f"{s['guardrail_abstention_rate_pct']}%")

        l1, l2, l3 = st.columns(3)
        l1.metric("Avg Retrieval Latency", f"{s['avg_retrieval_ms']} ms")
        l2.metric("Avg LLM Latency", f"{s['avg_generation_ms']} ms")
        l3.metric("Avg End-to-End Latency", f"{s['avg_total_ms']} ms")

        st.divider()
        st.markdown("### Per-Question Evaluation Breakdown")
        table_rows = [
            {
                "ID": r["id"],
                "Type": r["type"],
                "Result": "PASS" if r["passed"] else "FAIL",
                "Top Score": r["top_score"],
                "Abstained": r["abstained"],
                "Latency (ms)": r["total_ms"],
                "Question": r["question"],
            }
            for r in report["details"]
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)