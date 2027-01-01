import os
import json
import time
import numpy as np
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

load_dotenv()

VECTORSTORE_DIR = "vectorstore"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

REFUSAL_MESSAGE = (
    "Not found in the provided policy documents. "
    "Please verify with the Compliance or Finance team."
)

SYSTEM_INSTRUCTION = f"""You are an Enterprise Compliance & Policy Q&A Assistant.
Follow these strict rules for every answer:
1. Answer ONLY using the facts present in the provided Context chunks. Do not use outside knowledge.
2. Always cite your sources inline in the exact format: [Filename, Page X] (e.g., [AML_Transaction_Monitoring_Policy.pdf, Page 2]).
3. If the answer is not clearly supported by the provided Context, respond ONLY with:
"{REFUSAL_MESSAGE}"
4. Keep answers concise, accurate, and structured (use bullet points for rules or limits).
"""


class RAGEngine:
    def __init__(
        self,
        vectorstore_dir=VECTORSTORE_DIR,
        embedding_model_name=EMBEDDING_MODEL_NAME,
        model_name=DEFAULT_MODEL,
        top_k=4,
        min_score=0.25,
    ):
        self.vectorstore_dir = vectorstore_dir
        self.embedding_model_name = embedding_model_name
        self.model_name = model_name
        self.top_k = top_k
        self.min_score = min_score

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")

        self.client = genai.Client(api_key=api_key)
        self.embedder = SentenceTransformer(self.embedding_model_name)
        self.index = None
        self.chunks = []
        self.reload_index()

    def reload_index(self):
        """Load or reload FAISS index and chunk metadata from disk."""
        index_path = os.path.join(self.vectorstore_dir, "faiss.index")
        chunks_path = os.path.join(self.vectorstore_dir, "chunks.json")

        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            raise FileNotFoundError(
                f"Vector store not found in '{self.vectorstore_dir}/'. Run 'python ingest.py' first."
            )

        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def retrieve(self, query, top_k=None):
        """Embed user query and return top-k matching chunks with similarity scores."""
        k = min(top_k or self.top_k, len(self.chunks))
        query_vec = self.embedder.encode(
            [query], normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": round(float(score), 4),
            })
        return results

    def _build_context(self, retrieved_chunks):
        blocks = []
        for i, c in enumerate(retrieved_chunks, start=1):
            blocks.append(
                f"[Chunk {i} | File: {c['source']} | Page: {c['page']} | Score: {c['score']}]\n"
                f"{c['text']}"
            )
        return "\n\n".join(blocks)

    def answer(self, query, top_k=None):
        """Run end-to-end RAG: retrieve context, check guardrail, generate grounded answer."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(query, top_k=top_k)
        t1 = time.perf_counter()

        retrieval_ms = round((t1 - t0) * 1000, 1)

        # Guardrail 1: If even the top match is below min_score, abstain before calling LLM
        if not retrieved or retrieved[0]["score"] < self.min_score:
            return {
                "query": query,
                "answer": REFUSAL_MESSAGE,
                "sources": retrieved,
                "abstained": True,
                "retrieval_ms": retrieval_ms,
                "generation_ms": 0.0,
                "total_ms": retrieval_ms,
            }

        context_text = self._build_context(retrieved)
        user_prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            "Answer strictly based on the Context above with inline citations."
        )

        t2 = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
            ),
        )
        t3 = time.perf_counter()

        answer_text = (response.text or "").strip()
        generation_ms = round((t3 - t2) * 1000, 1)
        total_ms = round((t3 - t0) * 1000, 1)

        return {
            "query": query,
            "answer": answer_text,
            "sources": retrieved,
            "abstained": REFUSAL_MESSAGE.lower() in answer_text.lower(),
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
        }


if __name__ == "__main__":
    print("Initializing RAG Engine...")
    engine = RAGEngine()

    sample_questions = [
        "Within how many days must a SAR be filed with the FIU?",
        "What is the monthly corporate card limit for a Manager and can they buy crypto?",
        "What is the company's work-from-home reimbursement policy for internet bills?",
    ]

    print("\n=== Running 3 Quick Sanity Tests ===")
    for q in sample_questions:
        res = engine.answer(q)
        print(f"\nQ: {q}")
        print(f"A: {res['answer']}")
        top_src = res["sources"][0] if res["sources"] else None
        if top_src:
            print(
                f"Top Match: {top_src['source']} (Page {top_src['page']}, Score={top_src['score']}) "
                f"| Latency: {res['total_ms']} ms | Abstained: {res['abstained']}"
            )

    print("\n=== Interactive Mode (type 'exit' to quit) ===")
    while True:
        user_q = input("\nAsk a policy question: ").strip()
        if not user_q or user_q.lower() in {"exit", "quit"}:
            break
        res = engine.answer(user_q)
        print(f"\nAnswer:\n{res['answer']}")
        print(f"\n[Latency: {res['total_ms']} ms | Top Score: {res['sources'][0]['score']}]")