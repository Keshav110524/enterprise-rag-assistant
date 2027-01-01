# Enterprise Policy & Compliance RAG Assistant (v2)

A production-grade Retrieval-Augmented Generation (RAG) microservice for grounded Q&A over enterprise AML compliance policies, dense operational exception code catalogs, and role-restricted executive documents.

Upgraded from a monolithic FAISS prototype (**v1**) to a decoupled **FastAPI + Hybrid Search + Cross-Encoder Reranking + Pre-Retrieval RBAC + Role-Scoped Semantic Caching** architecture (**v2**), validated with measurable before-vs-after benchmarks and LLM-as-a-Judge evaluations.

## Key Engineering Upgrades (v1 -> v2)
- **Hybrid Search + Cross-Encoder Reranking:** Combines `FAISS IndexFlatIP` semantic embeddings (`all-MiniLM-L6-v2`) with `BM25Okapi` lexical search via **Reciprocal Rank Fusion (RRF)**, followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking with deterministic exact alphanumeric code boosting (eliminates lexical blindness on IDs like `EXC-209N`).
- **Pre-Retrieval RBAC Security:** Enforces role-based document filtering (`analyst`, `manager`, `executive`) *before* FAISS/BM25 retrieval so unauthorized confidential chunks never enter the LLM context window.
- **Role-Scoped SQLite Semantic Cache:** Caches grounded answers per role (cosine similarity >= 0.88) with an exact alphanumeric code-collision guard (`EXC-104B` never collides with `EXC-104C`), cutting repeat latency by **98.1%** (~52x faster) at zero LLM cost.
- **Decoupled FastAPI Microservice (`api.py`):** Exposes `/health`, `/api/v1/query`, `/api/v1/ingest` (with automatic cache invalidation), `/api/v1/cache`, and `/api/v1/metrics`, complete with Pydantic v2 contracts, `X-Request-ID` tracing, and sliding-window rate limiting.
- **Automated Benchmarking & LLM-as-a-Judge:** Evaluates retrieval Hit Rate, MRR, RBAC enforcement, cache latency, and structured Gemini Judge scores (Faithfulness, Answer Relevance, Citation Accuracy).

## Architecture
```text
Client (Streamlit UI / REST Consumer)
   |  POST /api/v1/query {query, role, top_k, use_cache}
   v
FastAPI Microservice (Rate Limit + X-Request-ID Tracing + Pydantic Validation)
   |
   +--> 1. Role-Scoped SQLite Semantic Cache (Sim >= 0.88 + Code-Collision Guard)
   |         `--> HIT: Return in ~15-20 ms (0 LLM API cost)
   |
   +--> 2. Pre-Retrieval RBAC Filter (analyst | manager | executive)
   |         +--> Dense Search: FAISS IndexFlatIP (384-dim normalized)
   |         `--> Lexical Search: BM25Okapi (preserves hyphenated IDs)
   |
   +--> 3. Reciprocal Rank Fusion (RRF, k=60) --> Top-12 Candidates
   |
   +--> 4. Cross-Encoder Reranker + Exact-Code Boost --> Top-3 Context Chunks
   |
   +--> 5. Guardrail Layer 1: Pre-LLM Relevance Gate (instant OOS / RBAC abstention)
   |
   `--> 6. Gemini Grounded Prompt (temp=0.1) + Layer 2 --> Inline Cited Answer + Cache Store
```

## v1 vs v2 Benchmark Results (16-Case Enterprise Stress Suite)
| Metric | v1 Baseline (FAISS Only) | v2 Enterprise (Hybrid + Rerank + RBAC + Cache) |
| :--- | :--- | :--- |
| **Exact-Code Hit Rate @3** | 66.7% (4/6) | **100.0% (6/6)** |
| **Exact-Code MRR (Rank Quality)** | 0.667 | **1.000** |
| **Exact-Code Fact Accuracy** | 66.7% (4/6) | **100.0% (6/6)** |
| **Standard Policy Accuracy** | 100.0% (3/3) | **100.0% (3/3)** |
| **RBAC Security (Analyst Isolation)** | 0.0% (0/3 leaked) | **100.0% (3/3 blocked)** |
| **Out-of-Scope Guardrail** | 100.0% (2/2) | **100.0% (2/2)** |
| **Semantic Cache Hit Rate** | 0.0% | **100.0% (2/2)** |
| **Avg Repeat Query Latency** | 786.7 ms | **15.1 ms (-98.1% / ~52x faster)** |

## Live FastAPI & LLM-as-a-Judge Scorecard
| Evaluation Dimension | Score |
| :--- | :--- |
| **LLM-Judge Faithfulness** | **5.0 / 5.0** |
| **LLM-Judge Answer Relevance** | **5.0 / 5.0** |
| **LLM-Judge Citation Accuracy** | **5.0 / 5.0** |
| **Live API RBAC Enforcement** | **PASS** |
| **Live API Semantic Cache Hit** | **PASS (20.4 ms)** |

## Tech Stack
- **Backend & API:** FastAPI, Uvicorn, Pydantic v2, HTTPX
- **Retrieval & Ranking:** `faiss-cpu`, `rank-bm25`, `sentence-transformers` (`all-MiniLM-L6-v2` + `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Caching & Persistence:** SQLite (Role-Scoped Semantic Cache)
- **LLM & Evaluation:** Google Gemini (`google-genai` SDK), LLM-as-a-Judge (Structured JSON)
- **Frontend & Packaging:** Streamlit (Dual-Mode API / Standalone), Docker & Docker Compose

## Run Locally (Decoupled Microservice Mode)
1. Clone & install dependencies:
   - `git clone https://github.com/Keshav110524/enterprise-rag-assistant.git`
   - `cd enterprise-rag-assistant`
   - `python -m venv venv && .\venv\Scripts\activate`
   - `pip install -r requirements.txt`
2. Configure `.env`:
   - `GEMINI_API_KEY=your_api_key_here`
   - `GEMINI_MODEL=gemini-3.5-flash-lite`
3. Build corpus/index and start both services in two terminals:
   - `python ingest.py`
   - Terminal 1 (FastAPI): `uvicorn api:app --host 127.0.0.1 --port 8000`
   - Terminal 2 (Streamlit UI): `streamlit run app.py`
4. Or run with Docker Compose:
   - `docker compose up --build`