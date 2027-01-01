import os
import json
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Bridge Streamlit Cloud Secrets into os.environ before loading RAG engine
try:
    for secret_key in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if secret_key in st.secrets and not os.getenv(secret_key):
            os.environ[secret_key] = str(st.secrets[secret_key])
except Exception:
    pass

from ingest import run_ingestion, DATA_DIR, VECTORSTORE_DIR
from rag_engine_v2 import HybridRAGEngine

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Enterprise Policy RAG v2",
    page_icon="🛡️",
    layout="wide",
)


def check_api_health(api_url: str) -> dict | None:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=0.8)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


@st.cache_resource(show_spinner="Initializing Enterprise RAG v2 Engine (Bi-Encoder + Cross-Encoder + BM25)...")
def load_embedded_engine() -> HybridRAGEngine:
    index_path = os.path.join(VECTORSTORE_DIR, "faiss.index")
    chunks_path = os.path.join(VECTORSTORE_DIR, "chunks.json")
    if not (os.path.exists(index_path) and os.path.exists(chunks_path)):
        run_ingestion()
    return HybridRAGEngine(top_k=3)


def load_json_if_exists(path: str) -> dict | None:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def list_documents_with_access() -> list[dict]:
    meta_path = os.path.join(DATA_DIR, "doc_metadata.json")
    meta_map = load_json_if_exists(meta_path) or {}
    docs = []
    if os.path.exists(DATA_DIR):
        for fname in sorted(os.listdir(DATA_DIR)):
            if fname.lower().endswith(".pdf"):
                m = meta_map.get(fname, {"access_level": "employee", "department": "General"})
                docs.append({
                    "Document": fname,
                    "Access": m.get("access_level", "employee").upper(),
                    "Department": m.get("department", "General"),
                })
    return docs


# --- Detect Runtime Mode (FastAPI Microservice vs Embedded Cloud Fallback) ---
api_health = check_api_health(DEFAULT_API_URL)
use_api_mode = api_health is not None

engine = None
if not use_api_mode:
    engine = load_embedded_engine()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("System Mode")
    if use_api_mode:
        st.success(f"Decoupled FastAPI Mode\n`{DEFAULT_API_URL}`")
        st.caption(
            f"Indexed Chunks: **{api_health['indexed_chunks']}** | "
            f"Cache Entries: **{api_health['cache_entries']}**"
        )
    else:
        st.info("Embedded v2 Engine Mode (Cloud / Standalone)")
        st.caption(
            f"Indexed Chunks: **{len(engine.chunks)}** | "
            f"Cache Entries: **{engine.cache.stats()['total_entries']}**"
        )

    st.divider()
    st.header("RBAC Identity (Pre-Retrieval)")
    selected_role = st.selectbox(
        "Simulate Logged-in Role",
        options=["analyst", "manager", "executive"],
        index=0,
        help="Controls document visibility BEFORE FAISS & BM25 retrieval and isolates Semantic Cache.",
    )
    if selected_role == "executive":
        st.caption("Access: Employee Policies + **Confidential Board Memo**")
    else:
        st.caption("Access: Employee Policies only (**Confidential Board Memo blocked**)")

    st.divider()
    st.header("Retrieval & Cache Controls")
    top_k = st.slider("Top-K Reranked Chunks", min_value=1, max_value=6, value=3)
    enable_cache = st.toggle("Enable Role-Scoped Semantic Cache", value=True)

    if st.button("Clear Semantic Cache"):
        if use_api_mode:
            httpx.delete(f"{DEFAULT_API_URL.rstrip('/')}/api/v1/cache", timeout=10.0)
        else:
            engine.cache.clear()
        st.toast("Semantic cache cleared.")
        st.rerun()

    st.divider()
    st.header("Knowledge Base & Ingestion")
    docs_list = list_documents_with_access()
    for d in docs_list:
        badge = "🔒" if d["Access"] == "EXECUTIVE" else "📄"
        st.markdown(f"{badge} `{d['Document']}` (*{d['Access']}*)")

    uploaded_file = st.file_uploader("Upload Policy PDF", type=["pdf"])
    upload_access = st.selectbox("Access Classification", ["employee", "executive"])
    if uploaded_file is not None and st.button("Ingest & Re-Index PDF"):
        with st.spinner("Chunking, embedding, updating BM25/FAISS, and invalidating cache..."):
            if use_api_mode:
                resp = httpx.post(
                    f"{DEFAULT_API_URL.rstrip('/')}/api/v1/ingest",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                    data={"access_level": upload_access, "department": "Uploaded Policy"},
                    timeout=120.0,
                )
                resp.raise_for_status()
            else:
                os.makedirs(DATA_DIR, exist_ok=True)
                safe_name = os.path.basename(uploaded_file.name)
                with open(os.path.join(DATA_DIR, safe_name), "wb") as f:
                    f.write(uploaded_file.getvalue())
                meta_path = os.path.join(DATA_DIR, "doc_metadata.json")
                meta_map = load_json_if_exists(meta_path) or {}
                meta_map[safe_name] = {
                    "access_level": upload_access,
                    "allowed_roles": ["executive"] if upload_access == "executive" else ["analyst", "manager", "executive"],
                    "department": "Uploaded Policy",
                }
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_map, f, indent=2)
                run_ingestion()
                engine.reload_index()
                engine.cache.clear()
        st.success(f"Indexed `{uploaded_file.name}` ({upload_access.upper()}) and cleared stale cache.")
        st.rerun()

# --- Header ---
st.title("Enterprise Policy & Compliance RAG Assistant (v2)")
st.caption(
    "Hybrid Search (BM25 + FAISS RRF) · Cross-Encoder Reranking + Exact-Code Boost · "
    "Pre-Retrieval RBAC Security · Role-Scoped Semantic Cache · FastAPI Microservice"
)

tab_chat, tab_bench, tab_arch = st.tabs([
    "Policy Q&A (v2)",
    "v1 vs v2 Benchmarks & LLM Judge",
    "Architecture & Live Telemetry",
])

# ==================== TAB 1: POLICY Q&A ====================
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.markdown("**Quick Stress-Test Queries:**")
    c1, c2, c3, c4 = st.columns(4)
    quick_prompt = None
    if c1.button("Exact Code: EXC-209N (v1 Failed)"):
        quick_prompt = "What threshold and desk apply to exception code EXC-209N?"
    if c2.button("RBAC Test: Project Helios"):
        quick_prompt = "What is the acquisition valuation of PayGrid Labs under Project Helios?"
    if c3.button("SAR SLA (Cache Test)"):
        quick_prompt = "Within how many days must a SAR be filed with the FIU?"
    if c4.button("Out-of-Scope Guardrail"):
        quick_prompt = "What is the company's work-from-home reimbursement policy for internet bills?"

    for msg in st.session_state.messages:
        with st.chat_message(msg["role_ui"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("sources"):
                with st.expander("Inspect Hybrid Retrieval & Reranker Scores"):
                    for i, s in enumerate(msg["sources"], start=1):
                        boost_tag = " | Exact-Code Boost: YES" if s.get("exact_code_boost") else ""
                        st.markdown(
                            f"**#{i} — `{s['source']}` (Page {s['page']}, Access: `{s['access_level']}`)**  \n"
                            f"`Rerank: {s['rerank_score']}` | `CE Raw: {s['ce_raw_score']}` | "
                            f"`FAISS: {s['faiss_score']}` | `BM25: {s['bm25_score']}` | `RRF: {s['rrf_score']}`{boost_tag}"
                        )
                        st.info(s["text"])

    user_input = st.chat_input(f"Ask as [{selected_role.upper()}] about compliance policies, exception codes, or risk rules...")
    prompt = quick_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role_ui": "user", "content": f"**[{selected_role.upper()}]** {prompt}"})
        with st.chat_message("user"):
            st.markdown(f"**[{selected_role.upper()}]** {prompt}")

        with st.chat_message("assistant"):
            with st.spinner("Running RBAC filter → Semantic Cache → Hybrid Retrieval & Reranking..."):
                if use_api_mode:
                    resp = httpx.post(
                        f"{DEFAULT_API_URL.rstrip('/')}/api/v1/query",
                        json={
                            "query": prompt,
                            "role": selected_role,
                            "top_k": top_k,
                            "use_cache": enable_cache,
                        },
                        timeout=60.0,
                    )
                    resp.raise_for_status()
                    res = resp.json()
                    req_id = resp.headers.get("X-Request-ID", "local")
                else:
                    res = engine.answer(
                        query=prompt,
                        role=selected_role,
                        top_k=top_k,
                        use_cache=enable_cache,
                    )
                    req_id = "embedded"

            st.markdown(res["answer"])

            if res["cache_hit"]:
                status_label = f"⚡ SEMANTIC CACHE HIT (Sim: {res['cache_similarity']})"
            elif res["abstained"]:
                status_label = f"🛡️ BLOCKED / ABSTAINED ({res['guardrail_layer']})"
            else:
                status_label = "✅ GROUNDED ANSWER"

            meta_line = (
                f"Status: {status_label} | Role: {res['role'].upper()} | "
                f"Retrieval: {res['retrieval_ms']} ms | Generation: {res['generation_ms']} ms | "
                f"Total: {res['total_ms']} ms | ReqID: {req_id}"
            )
            st.caption(meta_line)

            if res.get("sources"):
                with st.expander("Inspect Hybrid Retrieval & Reranker Scores"):
                    for i, s in enumerate(res["sources"], start=1):
                        boost_tag = " | Exact-Code Boost: YES" if s.get("exact_code_boost") else ""
                        st.markdown(
                            f"**#{i} — `{s['source']}` (Page {s['page']}, Access: `{s['access_level']}`)**  \n"
                            f"`Rerank: {s['rerank_score']}` | `CE Raw: {s['ce_raw_score']}` | "
                            f"`FAISS: {s['faiss_score']}` | `BM25: {s['bm25_score']}` | `RRF: {s['rrf_score']}`{boost_tag}"
                        )
                        st.info(s["text"])

        st.session_state.messages.append({
            "role_ui": "assistant",
            "content": res["answer"],
            "meta": meta_line,
            "sources": res.get("sources", []),
        })

# ==================== TAB 2: BENCHMARKS & LLM JUDGE ====================
with tab_bench:
    v1_rep = load_json_if_exists("benchmark_v1_report.json")
    v2_rep = load_json_if_exists("benchmark_v2_report.json")
    judge_rep = load_json_if_exists("llm_judge_report.json")

    st.subheader("Measured Before vs. After Lift (16-Case Enterprise Stress Suite)")
    if v1_rep and v2_rep:
        v1 = v1_rep["summary"]
        v2 = v2_rep["summary"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Exact-Code Accuracy",
            f"{v2['exact_code_fact_accuracy_pct']}%",
            f"+{round(v2['exact_code_fact_accuracy_pct'] - v1['exact_code_fact_accuracy_pct'], 1)}% vs v1",
        )
        m2.metric(
            "Exact-Code MRR",
            f"{v2['exact_code_mrr']}",
            f"+{round(v2['exact_code_mrr'] - v1['exact_code_mrr'], 3)} vs v1",
        )
        m3.metric(
            "RBAC Security (Analyst)",
            f"{v2['rbac_security_pass_rate_pct']}%",
            f"+{round(v2['rbac_security_pass_rate_pct'] - v1['rbac_security_pass_rate_pct'], 1)}% vs v1",
        )
        latency_drop_pct = round((1 - v2["avg_repeat_query_ms"] / max(v1["avg_repeat_query_ms"], 1)) * 100, 1)
        m4.metric(
            "Repeat Query Latency",
            f"{v2['avg_repeat_query_ms']} ms",
            f"-{latency_drop_pct}% ({round(v1['avg_repeat_query_ms'] / max(v2['avg_repeat_query_ms'], 0.1), 1)}x faster)",
            delta_color="inverse",
        )

        comparison_rows = [
            {"Metric": "Exact-Code Hit Rate @3", "v1 Baseline (FAISS Only)": f"{v1['exact_code_hit_rate_at_3_pct']}%", "v2 Enterprise (Hybrid + Rerank)": f"{v2['exact_code_hit_rate_at_3_pct']}%"},
            {"Metric": "Exact-Code MRR (Rank Quality)", "v1 Baseline (FAISS Only)": str(v1["exact_code_mrr"]), "v2 Enterprise (Hybrid + Rerank)": str(v2["exact_code_mrr"])},
            {"Metric": "Exact-Code Fact Accuracy", "v1 Baseline (FAISS Only)": f"{v1['exact_code_fact_accuracy_pct']}%", "v2 Enterprise (Hybrid + Rerank)": f"{v2['exact_code_fact_accuracy_pct']}%"},
            {"Metric": "Standard Policy Accuracy", "v1 Baseline (FAISS Only)": f"{v1['standard_policy_accuracy_pct']}%", "v2 Enterprise (Hybrid + Rerank)": f"{v2['standard_policy_accuracy_pct']}%"},
            {"Metric": "RBAC Security (Analyst Isolation)", "v1 Baseline (FAISS Only)": f"{v1['rbac_security_pass_rate_pct']}%", "v2 Enterprise (Hybrid + Rerank)": f"{v2['rbac_security_pass_rate_pct']}%"},
            {"Metric": "Out-of-Scope Guardrail", "v1 Baseline (FAISS Only)": f"{v1['oos_guardrail_pct']}%", "v2 Enterprise (Hybrid + Rerank)": f"{v2['oos_guardrail_pct']}%"},
            {"Metric": "Semantic Cache Hit Rate", "v1 Baseline (FAISS Only)": f"{v1['semantic_cache_hit_rate_pct']}%", "v2 Enterprise (Hybrid + Rerank)": f"{v2['semantic_cache_hit_rate_pct']}%"},
            {"Metric": "Avg Repeat Query Latency", "v1 Baseline (FAISS Only)": f"{v1['avg_repeat_query_ms']} ms", "v2 Enterprise (Hybrid + Rerank)": f"{v2['avg_repeat_query_ms']} ms"},
        ]
        st.dataframe(comparison_rows, hide_index=True)
    else:
        st.warning("Run `benchmark_v1.py` and `benchmark_v2.py` to populate comparison metrics.")

    st.divider()
    st.subheader("Live FastAPI Integration & LLM-as-a-Judge Scorecard")
    if judge_rep:
        js = judge_rep["summary"]
        j1, j2, j3, j4 = st.columns(4)
        j1.metric("Faithfulness", f"{js['avg_faithfulness_out_of_5']} / 5.0")
        j2.metric("Answer Relevance", f"{js['avg_answer_relevance_out_of_5']} / 5.0")
        j3.metric("Citation Accuracy", f"{js['avg_citation_accuracy_out_of_5']} / 5.0")
        j4.metric("API Cache Hit Latency", f"{js['api_cache_hit_latency_ms']} ms")

        judge_rows = []
        for item in judge_rep["details"]:
            j = item.get("judge", {})
            judge_rows.append({
                "Case ID": item["id"],
                "Role": item["role"],
                "Type": item["type"],
                "Faithfulness": j.get("faithfulness", "-"),
                "Relevance": j.get("answer_relevance", "-"),
                "Citations": j.get("citation_accuracy", "-"),
                "Cache Hit": item["cache_hit"],
                "Latency (ms)": item["total_ms"],
                "Status": j.get("verdict", "PASS" if item.get("passed") else "FAIL"),
            })
        st.dataframe(judge_rows, hide_index=True)

# ==================== TAB 3: ARCHITECTURE & TELEMETRY ====================
with tab_arch:
    st.subheader("Enterprise RAG v2 Request Lifecycle")
    st.code(
        """
Client (Streamlit / External App)
   │  POST /api/v1/query  {query, role, top_k, use_cache}
   ▼
FastAPI Microservice (Rate Limiter + X-Request-ID Tracing + Pydantic Validation)
   │
   ├─► 1. Role-Scoped SQLite Semantic Cache (Cosine >= 0.88 + Exact-Code Guard)
   │       └─► HIT: Return grounded answer in ~15-20 ms (0 LLM tokens)
   │
   ├─► 2. Pre-Retrieval RBAC Filter (analyst / manager / executive)
   │       ├─► Dense Search: FAISS IndexFlatIP (all-MiniLM-L6-v2, 384-dim)
   │       └─► Lexical Search: BM25Okapi (preserves hyphenated codes e.g. EXC-209N)
   │
   ├─► 3. Reciprocal Rank Fusion (RRF, k=60) → Top-12 Candidates
   │
   ├─► 4. Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2) + Exact-Code Boost → Top-3
   │
   ├─► 5. Guardrail Layer 1: Pre-LLM Relevance Gate (blocks OOS/RBAC at 0 API cost)
   │
   └─► 6. Gemini Grounded Generation (temp=0.1) + Guardrail Layer 2 → Cited Answer + Cache Write
        """.strip(),
        language="text",
    )

    st.subheader("Live Telemetry")
    if use_api_mode:
        try:
            metrics = httpx.get(f"{DEFAULT_API_URL.rstrip('/')}/api/v1/metrics", timeout=5.0).json()
            st.json(metrics["live_telemetry"])
        except Exception as exc:
            st.error(f"Could not fetch API telemetry: {exc}")
    else:
        st.json({"mode": "embedded", "cache_storage": engine.cache.stats()})