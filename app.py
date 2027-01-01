import os
import json
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Bridge Streamlit Cloud Secrets into os.environ before importing auth/engine
try:
    for secret_key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "JWT_SECRET_KEY",
        "APP_ENV",
        "DEMO_ANALYST_PASS",
        "DEMO_MANAGER_PASS",
        "DEMO_EXEC_PASS",
        "DEMO_ADMIN_PASS",
    ):
        if secret_key in st.secrets and not os.getenv(secret_key):
            os.environ[secret_key] = str(st.secrets[secret_key])
except Exception:
    pass

from auth import authenticate_user, create_access_token
from document_security import (
    MAX_PDF_SIZE_BYTES,
    PDFValidationError,
    DuplicatePolicyError,
    load_doc_metadata,
    save_versioned_pdf,
)
from ingest import DATA_DIR, ensure_index_exists, run_ingestion
from rag_engine_v2 import HybridRAGEngine

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Enterprise Policy & Compliance RAG",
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


@st.cache_resource(show_spinner="Initializing Embedded Hybrid RAG v2 Engine...")
def get_embedded_engine() -> HybridRAGEngine:
    ensure_index_exists()
    return HybridRAGEngine(top_k=3)


def load_json_if_exists(path: str) -> dict | None:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _auth_headers() -> dict:
    token = st.session_state.get("rag_auth_token", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _handle_api_error(resp: httpx.Response):
    if resp.status_code == 401:
        st.session_state.pop("rag_auth_token", None)
        st.session_state.pop("rag_auth_user", None)
        st.error("Session expired or unauthorized. Please sign in again.")
        st.rerun()
    try:
        detail = resp.json().get("detail", f"Request failed (HTTP {resp.status_code}).")
    except Exception:
        detail = f"Request failed (HTTP {resp.status_code})."
    raise RuntimeError(detail if isinstance(detail, str) else json.dumps(detail))


# --- Detect Runtime Mode ---
api_health = check_api_health(DEFAULT_API_URL)
use_api_mode = api_health is not None

# --- Authentication Gate (JWT Login Required) ---
if "rag_auth_user" not in st.session_state:
    st.title("Enterprise Policy & Compliance RAG Assistant")
    st.caption("Sign in required — RBAC document access and admin actions are strictly derived from your signed JWT.")

    _, col_mid, _ = st.columns([1, 2, 1])
    with col_mid:
        with st.form("rag_login_form"):
            st.subheader("Sign In")
            username = st.text_input("Username", placeholder="analyst / manager / executive / admin")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary")

            if submitted:
                if use_api_mode:
                    resp = httpx.post(
                        f"{DEFAULT_API_URL.rstrip('/')}/api/v1/auth/login",
                        json={"username": username, "password": password},
                        timeout=10.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["rag_auth_token"] = data["access_token"]
                        st.session_state["rag_auth_user"] = data["user"]
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
                else:
                    user = authenticate_user(username, password)
                    if user:
                        st.session_state["rag_auth_token"] = create_access_token(user)
                        st.session_state["rag_auth_user"] = user
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        st.info(
            "**Roles:** `analyst` / `manager` (employee policies) · "
            "`executive` (+ confidential board memos) · `admin` (+ upload, versioning & cache controls)"
        )
    st.stop()

current_user = st.session_state["rag_auth_user"]
user_role = current_user["role"]
is_admin = user_role == "admin"
embedded_engine = None if use_api_mode else get_embedded_engine()


# --- Unified Authenticated Operations ---
def query_rag(query_text: str, top_k: int, use_cache: bool) -> dict:
    if use_api_mode:
        resp = httpx.post(
            f"{DEFAULT_API_URL.rstrip('/')}/api/v1/query",
            headers=_auth_headers(),
            json={"query": query_text, "top_k": top_k, "use_cache": use_cache},
            timeout=60.0,
        )
        if resp.status_code != 200:
            _handle_api_error(resp)
        return resp.json()
    return embedded_engine.answer(query=query_text, role=user_role, top_k=top_k, use_cache=use_cache)


def fetch_documents() -> list[dict]:
    if use_api_mode:
        resp = httpx.get(f"{DEFAULT_API_URL.rstrip('/')}/api/v1/documents", headers=_auth_headers(), timeout=15.0)
        if resp.status_code != 200:
            _handle_api_error(resp)
        return resp.json()["documents"]

    metadata = load_doc_metadata(os.path.join(DATA_DIR, "doc_metadata.json"))
    visible = []
    for fname, info in sorted(metadata.items()):
        roles = info.get("allowed_roles", []) if isinstance(info, dict) else []
        if user_role in roles:
            visible.append({
                "filename": fname,
                "access_level": info.get("access_level", "restricted"),
                "allowed_roles": roles,
                "department": info.get("department", "General Policy"),
                "version": info.get("version", 1),
                "updated_at": info.get("updated_at"),
                "history_count": len(info.get("history", [])),
                "history": info.get("history", []),
            })
    return visible


def upload_policy_pdf(filename: str, raw_bytes: bytes, access_level: str, department: str) -> dict:
    if not is_admin:
        raise RuntimeError("Only Admin users can upload policy documents.")
    if len(raw_bytes) > MAX_PDF_SIZE_BYTES:
        raise RuntimeError("PDF exceeds the 10 MB maximum file size limit.")

    if use_api_mode:
        resp = httpx.post(
            f"{DEFAULT_API_URL.rstrip('/')}/api/v1/ingest",
            headers=_auth_headers(),
            files={"file": (filename, raw_bytes, "application/pdf")},
            data={"access_level": access_level, "department": department},
            timeout=120.0,
        )
        if resp.status_code != 200:
            _handle_api_error(resp)
        return resp.json()

    saved = save_versioned_pdf(
        filename=filename,
        raw_bytes=raw_bytes,
        access_level=access_level,
        department=department,
        uploaded_by=current_user["username"],
        data_dir=DATA_DIR,
        metadata_path=os.path.join(DATA_DIR, "doc_metadata.json"),
    )
    run_ingestion()
    embedded_engine.reload_index()
    embedded_engine.cache.clear()
    return saved


def clear_cache_action():
    if not is_admin:
        raise RuntimeError("Only Admin users can clear the semantic cache.")
    if use_api_mode:
        resp = httpx.delete(f"{DEFAULT_API_URL.rstrip('/')}/api/v1/cache", headers=_auth_headers(), timeout=15.0)
        if resp.status_code != 200:
            _handle_api_error(resp)
    else:
        embedded_engine.cache.clear()


# --- Sidebar ---
with st.sidebar:
    st.header("Signed-In Identity")
    st.success(f"**{current_user['full_name']}**\nRole: `{user_role.upper()}`")
    if st.button("Sign Out"):
        st.session_state.pop("rag_auth_token", None)
        st.session_state.pop("rag_auth_user", None)
        st.session_state.pop("rag_chat_history", None)
        st.rerun()

    st.divider()
    st.header("System Mode")
    if use_api_mode:
        st.info(f"Decoupled FastAPI Mode\n`{DEFAULT_API_URL}`")
        st.caption(
            f"Indexed Chunks: **{api_health['indexed_chunks']}** | "
            f"Cache Entries: **{api_health['cache_entries']}**"
        )
    else:
        st.info("Embedded RAG Mode (Cloud / Standalone)")
        st.caption(f"Indexed Chunks: **{len(embedded_engine.chunks)}**")

    st.divider()
    st.header("Query Controls")
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=6, value=3)
    use_cache = st.toggle("Role-Scoped Semantic Cache", value=True)

    if is_admin:
        st.divider()
        st.header("Admin Controls")
        if st.button("Clear Semantic Cache"):
            try:
                clear_cache_action()
                st.toast("Semantic cache cleared.")
                st.rerun()
            except RuntimeError as err:
                st.error(str(err))

        with st.form("admin_upload_form", clear_on_submit=True):
            st.subheader("Upload / Update Policy PDF")
            uploaded_file = st.file_uploader("Select PDF (max 10 MB)", type=["pdf"])
            access_level = st.selectbox("Access Level", options=["employee", "manager", "executive"])
            department = st.text_input("Department", value="Compliance Policy")
            up_btn = st.form_submit_button("Validate, Version & Ingest", type="primary")

            if up_btn:
                if uploaded_file is None:
                    st.error("Please select a PDF file first.")
                else:
                    try:
                        with st.spinner("Validating PDF, archiving prior version (if any), and re-indexing..."):
                            res = upload_policy_pdf(
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                access_level,
                                department,
                            )
                        msg = f"Ingested `{res['filename']}` as **v{res['version']}**."
                        if res.get("previous_archived_as"):
                            msg += f" Previous version archived at `{res['previous_archived_as']}`."
                        st.success(msg)
                        st.rerun()
                    except (PDFValidationError, DuplicatePolicyError, RuntimeError) as err:
                        st.error(str(err))

# --- Main Content ---
st.title("Enterprise Policy & Compliance RAG Assistant")
st.caption(
    "JWT-Enforced Fail-Closed RBAC · Hybrid BM25 + FAISS RRF · "
    "Cross-Encoder Reranking · Versioned Policy Governance"
)

tab_chat, tab_docs, tab_bench = st.tabs([
    "Policy Q&A Assistant",
    "Authorized Policy Catalog & Versions",
    "Evaluation Benchmarks",
])

# ==================== TAB 1: POLICY Q&A ====================
with tab_chat:
    if "rag_chat_history" not in st.session_state:
        st.session_state["rag_chat_history"] = []

    for msg in st.session_state["rag_chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                meta = msg["meta"]
                st.caption(
                    f"Role: `{meta['role']}` | Guardrail: `{meta['guardrail_layer']}` | "
                    f"Cache Hit: `{meta['cache_hit']}` | Latency: `{meta['total_ms']} ms`"
                )
            if msg.get("sources"):
                with st.expander(f"Retrieved Evidence ({len(msg['sources'])} chunks)"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"**{s['source']} (p.{s['page']})** · Access: `{s['access_level']}` · "
                            f"Rerank: `{s['rerank_score']:.3f}` · Exact Boost: `{s['exact_code_boost']}`"
                        )
                        st.caption(s["text"][:450] + ("..." if len(s["text"]) > 450 else ""))

    prompt = st.chat_input(f"Ask a compliance question as {user_role.upper()}...")
    if prompt:
        st.session_state["rag_chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching authorized policies (Hybrid BM25 + FAISS + Reranker)..."):
                try:
                    res = query_rag(prompt, top_k=top_k, use_cache=use_cache)
                    st.markdown(res["answer"])
                    st.caption(
                        f"Role: `{res['role']}` | Guardrail: `{res['guardrail_layer']}` | "
                        f"Cache Hit: `{res['cache_hit']}` | Latency: `{res['total_ms']} ms`"
                    )
                    if res.get("sources"):
                        with st.expander(f"Retrieved Evidence ({len(res['sources'])} chunks)"):
                            for s in res["sources"]:
                                st.markdown(
                                    f"**{s['source']} (p.{s['page']})** · Access: `{s['access_level']}` · "
                                    f"Rerank: `{s['rerank_score']:.3f}` · Exact Boost: `{s['exact_code_boost']}`"
                                )
                                st.caption(s["text"][:450] + ("..." if len(s["text"]) > 450 else ""))

                    st.session_state["rag_chat_history"].append({
                        "role": "assistant",
                        "content": res["answer"],
                        "meta": {
                            "role": res["role"],
                            "guardrail_layer": res["guardrail_layer"],
                            "cache_hit": res["cache_hit"],
                            "total_ms": res["total_ms"],
                        },
                        "sources": res.get("sources", []),
                    })
                except RuntimeError as err:
                    st.error(str(err))

# ==================== TAB 2: AUTHORIZED POLICIES & VERSIONS ====================
with tab_docs:
    st.subheader(f"Policies Accessible to `{user_role.upper()}` (Fail-Closed RBAC)")
    docs = fetch_documents()
    if docs:
        rows = [
            {
                "Policy File": d["filename"],
                "Version": f"v{d['version']}",
                "Access Level": d["access_level"],
                "Allowed Roles": ", ".join(d["allowed_roles"]),
                "Department": d["department"],
                "Archived Versions": d["history_count"],
                "Last Updated": d.get("updated_at") or "Seeded",
            }
            for d in docs
        ]
        st.dataframe(rows, hide_index=True)

        for d in docs:
            if d["history"]:
                with st.expander(f"Version Archive for {d['filename']} ({len(d['history'])} prior versions)"):
                    st.dataframe(d["history"], hide_index=True)
    else:
        st.info("No authorized policy documents available for your role.")

# ==================== TAB 3: BENCHMARKS ====================
with tab_bench:
    st.subheader("Offline & Live Evaluation Benchmarks (v1 vs v2)")
    c1, c2 = st.columns(2)
    b1 = load_json_if_exists("benchmark_v1_report.json")
    b2 = load_json_if_exists("benchmark_v2_report.json")
    if b1:
        with c1:
            st.markdown("**v1 Baseline Summary**")
            st.json(b1.get("summary", b1))
    if b2:
        with c2:
            st.markdown("**v2 Enterprise Summary**")
            st.json(b2.get("summary", b2))

    judge = load_json_if_exists("llm_judge_report.json")
    if judge:
        st.markdown("**LLM-as-a-Judge Report**")
        st.json(judge.get("summary", judge))