import os
import re
import json
import time
import faiss
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai
from google.genai import types
from semantic_cache import SemanticCache, extract_alnum_codes

load_dotenv()

VECTORSTORE_DIR = "vectorstore"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
VALID_ROLES = {"analyst", "manager", "executive"}

SYSTEM_PROMPT = """You are an Enterprise Compliance & Policy Assistant.
Answer the user's question strictly and ONLY using the provided Context chunks.

Rules:
1. If the answer is not explicitly supported by the Context, respond with exactly:
   "Not found in the provided policy documents. Please verify with the Compliance or Finance team."
2. Never fabricate numbers, codes, dates, SLA timelines, or policy rules.
3. Include inline citations after every factual claim using the exact format: [Filename, Page X].
4. Be concise, accurate, and directly answer every part of the question."""


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase tokenizer preserving hyphenated alphanumeric codes like EXC-209N."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class HybridRAGEngine:
    def __init__(
        self,
        top_k: int = 3,
        min_rerank_score: float = -4.0,
        cache_threshold: float = 0.88,
    ):
        self.top_k = top_k
        self.min_rerank_score = min_rerank_score

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing in environment/.env")

        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.client = genai.Client(api_key=api_key)

        print(f"Loading Bi-Encoder: {EMBED_MODEL_NAME}...")
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)

        print(f"Loading Cross-Encoder Reranker: {RERANK_MODEL_NAME}...")
        self.reranker = CrossEncoder(RERANK_MODEL_NAME)

        self.cache = SemanticCache(similarity_threshold=cache_threshold)

        self.index = None
        self.chunks = []
        self.bm25 = None
        self.reload_index()

    def reload_index(self):
        index_path = os.path.join(VECTORSTORE_DIR, "faiss.index")
        chunks_path = os.path.join(VECTORSTORE_DIR, "chunks.json")

        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        tokenized_corpus = [tokenize_for_bm25(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _allowed_chunk_indices(self, role: str) -> set[int]:
        role_norm = role.lower().strip()
        allowed = set()
        for idx, chunk in enumerate(self.chunks):
            roles = [r.lower() for r in chunk.get("allowed_roles", ["analyst", "manager", "executive"])]
            if role_norm in roles:
                allowed.add(idx)
        return allowed

    def retrieve(
        self,
        query: str,
        role: str = "analyst",
        top_k: int | None = None,
        candidate_k: int = 12,
        query_vec: np.ndarray | None = None,
    ):
        k_final = top_k or self.top_k
        allowed_ids = self._allowed_chunk_indices(role)
        if not allowed_ids:
            return []

        total_docs = len(self.chunks)
        search_depth = min(total_docs, max(candidate_k * 4, 50))

        # 1. Dense Semantic Search (FAISS) with Pre-Retrieval RBAC Filter
        if query_vec is None:
            query_vec = self.embedder.encode([query], normalize_embeddings=True)[0]
        q_mat = np.asarray([query_vec], dtype=np.float32)
        dense_scores, dense_indices = self.index.search(q_mat, search_depth)

        dense_rank_map = {}
        dense_score_map = {}
        dense_rank = 1
        for idx, score in zip(dense_indices[0], dense_scores[0]):
            idx = int(idx)
            if idx >= 0 and idx in allowed_ids:
                dense_rank_map[idx] = dense_rank
                dense_score_map[idx] = float(score)
                dense_rank += 1
                if dense_rank > candidate_k:
                    break

        # 2. Lexical Exact-Keyword Search (BM25) with Pre-Retrieval RBAC Filter
        q_tokens = tokenize_for_bm25(query)
        bm25_raw = np.array(self.bm25.get_scores(q_tokens), dtype=np.float64)
        for idx in range(total_docs):
            if idx not in allowed_ids:
                bm25_raw[idx] = -1.0

        bm25_sorted = np.argsort(bm25_raw)[::-1][:candidate_k]
        bm25_rank_map = {}
        bm25_score_map = {}
        for rank, idx in enumerate(bm25_sorted, start=1):
            idx = int(idx)
            score = float(bm25_raw[idx])
            if score > 0 and idx in allowed_ids:
                bm25_rank_map[idx] = rank
                bm25_score_map[idx] = score

        # 3. Reciprocal Rank Fusion (RRF) strictly over RBAC-allowed candidates
        rrf_k = 60
        candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
        if not candidate_ids:
            return []

        rrf_scores = {}
        for idx in candidate_ids:
            score = 0.0
            if idx in dense_rank_map:
                score += 1.0 / (rrf_k + dense_rank_map[idx])
            if idx in bm25_rank_map:
                score += 1.0 / (rrf_k + bm25_rank_map[idx])
            rrf_scores[idx] = score

        fused_ids = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:candidate_k]

        # 4. Cross-Encoder Reranking + Exact Alphanumeric Identifier Boost
        pairs = [(query, self.chunks[idx]["text"]) for idx in fused_ids]
        ce_scores = self.reranker.predict(pairs)
        query_codes = extract_alnum_codes(query)

        scored_candidates = []
        for idx, raw_ce in zip(fused_ids, ce_scores):
            raw_ce = float(raw_ce)
            chunk_lower = self.chunks[idx]["text"].lower()
            exact_code_match = bool(query_codes) and any(
                re.search(rf"\b{re.escape(code)}\b", chunk_lower) for code in query_codes
            )
            # Boost exact-ID matches so neural subword tokenization never demotes them
            final_score = raw_ce + (6.0 if exact_code_match else 0.0)
            scored_candidates.append((idx, raw_ce, final_score, exact_code_match))

        scored_candidates.sort(key=lambda x: x[2], reverse=True)
        top_candidates = scored_candidates[:k_final]

        results = []
        for idx, raw_ce, final_score, exact_match in top_candidates:
            chunk = self.chunks[idx]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                "access_level": chunk.get("access_level", "employee"),
                "faiss_score": round(dense_score_map.get(idx, 0.0), 4),
                "bm25_score": round(bm25_score_map.get(idx, 0.0), 4),
                "rrf_score": round(rrf_scores[idx], 5),
                "ce_raw_score": round(raw_ce, 4),
                "exact_code_boost": exact_match,
                "rerank_score": round(final_score, 4),
            })

        return results

    def answer(
        self,
        query: str,
        role: str = "analyst",
        top_k: int | None = None,
        use_cache: bool = True,
    ):
        role_norm = role.lower().strip()
        if role_norm not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {sorted(VALID_ROLES)}.")

        t0 = time.perf_counter()

        # Compute query embedding once (shared by Semantic Cache + FAISS)
        query_vec = self.embedder.encode([query], normalize_embeddings=True)[0]

        # 1. Role-Scoped Semantic Cache Lookup
        if use_cache:
            cached = self.cache.lookup(role_norm, query, query_vec)
            if cached:
                total_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {
                    "answer": cached["answer"],
                    "sources": cached["sources"],
                    "abstained": cached["abstained"],
                    "guardrail_layer": cached["guardrail_layer"],
                    "role": role_norm,
                    "cache_hit": True,
                    "cache_similarity": cached["cache_similarity"],
                    "retrieval_ms": total_ms,
                    "generation_ms": 0.0,
                    "total_ms": total_ms,
                }

        # 2. RBAC-Filtered Hybrid Retrieval + Reranking
        sources = self.retrieve(
            query,
            role=role_norm,
            top_k=top_k,
            query_vec=query_vec,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)

        # 3. Guardrail 1: Pre-LLM Cross-Encoder Relevance Gate
        if not sources or sources[0]["rerank_score"] < self.min_rerank_score:
            return {
                "answer": "Not found in the provided policy documents. Please verify with the Compliance or Finance team.",
                "sources": sources,
                "abstained": True,
                "guardrail_layer": "Layer 1 (RBAC / Cross-Encoder Gate)",
                "role": role_norm,
                "cache_hit": False,
                "cache_similarity": None,
                "retrieval_ms": retrieval_ms,
                "generation_ms": 0.0,
                "total_ms": retrieval_ms,
            }

        # 4. Grounded LLM Generation
        context_blocks = [
            f"[{s['source']}, Page {s['page']}]\n{s['text']}"
            for s in sources
        ]
        user_prompt = (
            "Context:\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nQuestion: {query}\nAnswer:"
        )

        t1 = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        generation_ms = round((time.perf_counter() - t1) * 1000, 1)
        answer_text = (response.text or "").strip()
        abstained = "not found in the provided policy documents" in answer_text.lower()
        layer = "Layer 2 (Prompt Grounding)" if abstained else "None"

        # 5. Store Grounded Answer in Role-Scoped Semantic Cache
        if use_cache and not abstained:
            self.cache.store(
                role=role_norm,
                query=query,
                query_vec=query_vec,
                answer=answer_text,
                sources=sources,
                abstained=abstained,
                guardrail_layer=layer,
            )

        return {
            "answer": answer_text,
            "sources": sources,
            "abstained": abstained,
            "guardrail_layer": layer,
            "role": role_norm,
            "cache_hit": False,
            "cache_similarity": None,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_ms": round(retrieval_ms + generation_ms, 1),
        }