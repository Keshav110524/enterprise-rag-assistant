import os
import json
import time
import uuid
import logging
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ingest import run_ingestion, DATA_DIR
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
    "queries_by_role": {"analyst": 0, "manager": 0, "executive": 0},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Booting Enterprise RAG v2 Engine...")
    engine = HybridRAGEngine(top_k=3)
    logger.info("RAG Engine ready | Indexed chunks: %d", len(engine.chunks))
    yield
    logger.info("Shutting down Enterprise RAG v2 API.")


app = FastAPI(
    title="Enterprise Policy & Compliance RAG API (v2)",
    description="Decoupled RAG microservice with Hybrid Search (BM25 + FAISS RRF), Cross-Encoder Reranking, Pre-Retrieval RBAC, and Role-Scoped Semantic Caching.",
    version="2.0.0",
    lifespan=lifespan,
)


# --- Middleware: Request Tracing + Sliding-Window Rate Limiter ---
@app.middleware("http")
async def request_tracing_and_rate_limit(request: Request, call_next):
    req_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    # Exempt health/docs from rate limiting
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


# --- Pydantic Request/Response Contracts ---
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="User compliance question")
    role: Literal["analyst", "manager", "executive"] = Field(
        default="analyst",
        description="RBAC role used for pre-retrieval document filtering and cache isolation",
    )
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


# --- Endpoints ---
@app.get("/health")
def health_check():
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    return {
        "status": "healthy",
        "version": "2.0.0",
        "indexed_chunks": len(engine.chunks),
        "llm_model": engine.model_name,
        "cache_entries": engine.cache.stats()["total_entries"],
    }


@app.post("/api/v1/query", response_model=QueryResponse)
def query_policies(payload: QueryRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")

    try:
        result = engine.answer(
            query=payload.query,
            role=payload.role,
            top_k=payload.top_k,
            use_cache=payload.use_cache,
        )
    except Exception as exc:
        logger.exception("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Inference error: {str(exc)}")

    telemetry["total_queries"] += 1
    telemetry["total_latency_ms"] += result["total_ms"]
    telemetry["queries_by_role"][payload.role] += 1
    if result["cache_hit"]:
        telemetry["cache_hits"] += 1
    if result["abstained"]:
        telemetry["abstained_or_blocked"] += 1

    return result


@app.post("/api/v1/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    access_level: Literal["employee", "executive"] = Form("employee"),
    department: str = Form("Uploaded Policy"),
):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = os.path.basename(file.filename)
    os.makedirs(DATA_DIR, exist_ok=True)
    save_path = os.path.join(DATA_DIR, safe_name)

    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    # Update RBAC metadata map
    meta_path = os.path.join(DATA_DIR, "doc_metadata.json")
    doc_meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            doc_meta = json.load(f)

    allowed_roles = ["executive"] if access_level == "executive" else ["analyst", "manager", "executive"]
    doc_meta[safe_name] = {
        "access_level": access_level,
        "allowed_roles": allowed_roles,
        "department": department,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(doc_meta, f, indent=2)

    # Re-index FAISS + reload BM25 + invalidate stale semantic cache
    run_ingestion()
    engine.reload_index()
    engine.cache.clear()

    return {
        "status": "ingested",
        "filename": safe_name,
        "access_level": access_level,
        "allowed_roles": allowed_roles,
        "total_indexed_chunks": len(engine.chunks),
        "cache_invalidated": True,
    }


@app.delete("/api/v1/cache")
def clear_semantic_cache():
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    engine.cache.clear()
    return {"status": "cache_cleared"}


@app.get("/api/v1/metrics")
def get_metrics():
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