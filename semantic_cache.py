import os
import re
import json
import time
import sqlite3
import numpy as np

CACHE_DB_PATH = os.path.join("vectorstore", "semantic_cache.db")


def extract_alnum_codes(text: str) -> list[str]:
    """Extract alphanumeric policy/exception codes like EXC-104B."""
    return sorted(set(re.findall(r"\b[a-z]{2,}-\d+[a-z0-9]*\b", text.lower())))


class SemanticCache:
    def __init__(self, db_path: str = CACHE_DB_PATH, similarity_threshold: float = 0.88):
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    codes_json TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    answer TEXT NOT NULL,
                    sources_json TEXT NOT NULL,
                    abstained INTEGER NOT NULL,
                    guardrail_layer TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_role ON semantic_cache(role)"
            )
            conn.commit()

    def lookup(self, role: str, query: str, query_vec: np.ndarray):
        role = role.lower().strip()
        query_codes = extract_alnum_codes(query)
        q_vec = np.asarray(query_vec, dtype=np.float32).reshape(-1)

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT query_text, codes_json, embedding, answer, sources_json, abstained, guardrail_layer
                FROM semantic_cache
                WHERE role = ?
                """,
                (role,),
            ).fetchall()

        best_match = None
        best_sim = -1.0

        for q_text, codes_json, emb_blob, answer, sources_json, abstained, layer in rows:
            # Prevent false cache hits across different alphanumeric codes (e.g. EXC-104B vs EXC-104C)
            if json.loads(codes_json) != query_codes:
                continue

            cached_vec = np.frombuffer(emb_blob, dtype=np.float32)
            if cached_vec.shape != q_vec.shape:
                continue

            sim = float(np.dot(q_vec, cached_vec))
            if sim >= self.similarity_threshold and sim > best_sim:
                best_sim = sim
                best_match = {
                    "matched_query": q_text,
                    "cache_similarity": round(sim, 4),
                    "answer": answer,
                    "sources": json.loads(sources_json),
                    "abstained": bool(abstained),
                    "guardrail_layer": layer,
                }

        return best_match

    def store(
        self,
        role: str,
        query: str,
        query_vec: np.ndarray,
        answer: str,
        sources: list,
        abstained: bool,
        guardrail_layer: str,
    ):
        role = role.lower().strip()
        codes_json = json.dumps(extract_alnum_codes(query))
        emb_blob = np.asarray(query_vec, dtype=np.float32).reshape(-1).tobytes()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_cache
                (role, query_text, codes_json, embedding, answer, sources_json, abstained, guardrail_layer, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    role,
                    query,
                    codes_json,
                    emb_blob,
                    answer,
                    json.dumps(sources, ensure_ascii=False),
                    int(abstained),
                    guardrail_layer,
                    time.time(),
                ),
            )
            conn.commit()

    def clear(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache")
            conn.commit()

    def stats(self):
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0]
            by_role = dict(
                conn.execute(
                    "SELECT role, COUNT(*) FROM semantic_cache GROUP BY role"
                ).fetchall()
            )
        return {"total_entries": total, "by_role": by_role}