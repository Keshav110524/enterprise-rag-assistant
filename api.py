import os
import json
import time
import uuid
import logging
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

load_dotenv()

from auth import authenticate_user, create_access_token, get_current_user, require_roles
from document_security import (
    MAX_PDF_SIZE_BYTES,
    PDFValidationError,
    DuplicatePolicyError,
    load_doc_metadata,
    save_versioned_pdf,
)
from ingest import run_ingestion, ensure_index_exists, DATA_DIR
from rag_engine_v2 import HybridRAGEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("enterprise-rag-api")

# --- Global Runtime State ---
engine: HybridRAGEngine | None = None
rate_buckets: dict[str, deque[float]] = defaultdict(deque)
RATE_LIMIT_REQUESTS = 30
RATE_LIMIT_WINDOW_SEC = 60

telemetry = {
    "started_at": time.time(),
    "total_queries": 0,
    "cache_hits": 0,
    "abstained_or_blocked": 0,
    "total_latency_ms": 0.0,
    "queries_by_role": {"analyst": 0, "manager": 0, "executive": 0, "admin": 0},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Checking vectorstore availability (auto-index on boot)...")
    rebuilt = ensure_index_exists()
    if rebuilt:
        logger.info("Vectorstore auto-built successfully on startup.")
    logger.info("Booting Enterprise RAG v2 Engine...")
    engine = HybridRAGEngine(top_k=3)
    logger.info("RAG Engine ready | Indexed chunks: %d", len(engine.chunks))
    yield
    logger.info("Shutting down Enterprise RAG v2 API.")


app = FastAPI(
    title="Enterprise Policy & Compliance RAG API (v2.1 Secured)",
    description="JWT-secured RAG microservice with Hybrid Search (BM25 + FAISS RRF), Cross-Encoder Reranking, Fail-Closed Pre-Retrieval RBAC, Versioned PDF Ingestion, and Role-Scoped Semantic Caching.",
    version="2.1.0",
    lifespan=lifespan,
)


# --- Middleware: Request Tracing + Sliding-Window Rate Limiter ---
@app.middleware("http")
async def request_tracing_and_rate_limit(request: Request, call_next):
    req_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    if request.url.path.startswith("/api/"):
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        bucket = rate_buckets[client_ip]
        while bucket and (now - bucket[0]) > RATE_LIMIT_WINDOW_SEC:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_REQUESTS:
            return JSONResponse(
                status_code=429,
                content={
                    "error": "Rate limit exceeded",
                    "limit": f"{RATE_LIMIT_REQUESTS} requests per {RATE_LIMIT_WINDOW_SEC}s",
                    "request_id": req_id,
                },
            )
        bucket.append(now)

    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    logger.info(
        "req_id=%s method=%s path=%s status=%d latency_ms=%.1f",
        req_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


# --- Pydantic Contracts ---
class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=50)
    password: str = Field(..., min_length=4, max_length=128)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="User compliance question")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of reranked chunks to send to LLM")
    use_cache: bool = Field(default=True, description="Enable role-scoped semantic caching")


class SourceChunk(BaseModel):
    chunk_id: int
    source: str
    page: int
    text: str
    access_level: str
    faiss_score: float
    bm25_score: float
    rrf_score: float
    ce_raw_score: float
    exact_code_boost: bool
    rerank_score: float


class QueryResponse(BaseModel):
    answer: str
    role: str
    abstained: bool
    guardrail_layer: str
    cache_hit: bool
    cache_similarity: float | None = None
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    sources: list[SourceChunk]


# --- Public Endpoints ---
@app.get("/health")
def health_check():
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    return {
        "status": "healthy",
        "version": "2.1.0",
        "indexed_chunks": len(engine.chunks),
        "llm_model": engine.model_name,
        "cache_entries": engine.cache.stats()["total_entries"],
    }


@app.post("/api/v1/auth/login")
def login(payload: LoginRequest):
    user = authenticate_user(payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = create_access_token(user)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user,
    }


@app.get("/api/v1/auth/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return current_user


# --- Authenticated Endpoints ---
@app.post("/api/v1/query", response_model=QueryResponse)
def query_policies(
    payload: QueryRequest,
    current_user: dict = Depends(get_current_user),
):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")

    # Role is strictly derived from verified JWT token (never trusted from client payload)
    user_role = current_user["role"]

    try:
        result = engine.answer(
            query=payload.query,
            role=user_role,
            top_k=payload.top_k,
            use_cache=payload.use_cache,
        )
    except Exception:
        logger.exception("Query failed for user=%s role=%s", current_user["username"], user_role)
        raise HTTPException(status_code=500, detail="Query failed due to an internal error.")

    telemetry["total_queries"] += 1
    telemetry["total_latency_ms"] += result["total_ms"]
    telemetry["queries_by_role"][user_role] = telemetry["queries_by_role"].get(user_role, 0) + 1
    if result["cache_hit"]:
        telemetry["cache_hits"] += 1
    if result["abstained"]:
        telemetry["abstained_or_blocked"] += 1

    return result


@app.get("/api/v1/documents")
def list_policy_documents(current_user: dict = Depends(get_current_user)):
    """List authorized policy documents along with active version and archive history."""
    metadata = load_doc_metadata(os.path.join(DATA_DIR, "doc_metadata.json"))
    user_role = current_user["role"]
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
    return {"count": len(visible), "documents": visible}


# --- RAG #1, #2, #3: Admin-Only Validated & Versioned PDF Upload ---
@app.post("/api/v1/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    access_level: Literal["employee", "manager", "executive"] = Form("employee"),
    department: str = Form("Uploaded Policy"),
    current_user: dict = Depends(require_roles("admin")),
):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")

    # Stream-read with hard 10 MB memory cap before touching disk (RAG #2)
    chunks = []
    total_size = 0
    while True:
        part = await file.read(1024 * 1024)
        if not part:
            break
        total_size += len(part)
        if total_size > MAX_PDF_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds the 10 MB maximum file size limit.")
        chunks.append(part)
    raw_bytes = b"".join(chunks)

    try:
        saved = save_versioned_pdf(
            filename=file.filename or "",
            raw_bytes=raw_bytes,
            access_level=access_level,
            department=department,
            uploaded_by=current_user["username"],
            data_dir=DATA_DIR,
            metadata_path=os.path.join(DATA_DIR, "doc_metadata.json"),
        )
    except PDFValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DuplicatePolicyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    # Re-index FAISS + reload BM25 + invalidate stale semantic cache
    ingest_stats = run_ingestion()
    engine.reload_index()
    engine.cache.clear()

    return {
        "status": "ingested",
        "uploaded_by": current_user["username"],
        **saved,
        "total_indexed_chunks": len(engine.chunks),
        "skipped_unconfigured_pdfs": ingest_stats["skipped_unconfigured"],
        "cache_invalidated": True,
    }


# --- RAG #1: Admin-Only Semantic Cache Clear ---
@app.delete("/api/v1/cache")
def clear_semantic_cache(current_user: dict = Depends(require_roles("admin"))):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    engine.cache.clear()
    return {"status": "cache_cleared", "cleared_by": current_user["username"]}


@app.get("/api/v1/metrics")
def get_metrics(current_user: dict = Depends(get_current_user)):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")

    total = telemetry["total_queries"]
    avg_ms = round(telemetry["total_latency_ms"] / total, 1) if total > 0 else 0.0
    hit_rate = round((telemetry["cache_hits"] / total) * 100, 1) if total > 0 else 0.0

    benchmarks = {}
    for key, fname in [("v1", "benchmark_v1_report.json"), ("v2", "benchmark_v2_report.json")]:
        if os.path.exists(fname):
            with open(fname, "r", encoding="utf-8") as f:
                benchmarks[key] = json.load(f).get("summary", {})

    return {
        "uptime_sec": round(time.time() - telemetry["started_at"], 1),
        "live_telemetry": {
            "total_queries": total,
            "cache_hits": telemetry["cache_hits"],
            "cache_hit_rate_pct": hit_rate,
            "abstained_or_blocked": telemetry["abstained_or_blocked"],
            "avg_latency_ms": avg_ms,
            "queries_by_role": telemetry["queries_by_role"],
        },
        "cache_storage": engine.cache.stats(),
        "benchmarks": benchmarks,
    }