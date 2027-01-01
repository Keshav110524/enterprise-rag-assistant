import os
import json
import logging
import faiss
import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from document_security import load_doc_metadata, resolve_allowed_roles

logger = logging.getLogger("enterprise-rag-ingest")

DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def extract_and_chunk_pdfs() -> tuple[list[dict], list[str]]:
    doc_meta_map = load_doc_metadata(os.path.join(DATA_DIR, "doc_metadata.json"))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    skipped_unconfigured = []
    chunk_id = 0
    pdf_files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))

    for filename in pdf_files:
        # RAG #4 (Fail-Closed RBAC): No explicit allowed_roles => hidden from everyone (never indexed)
        allowed_roles = resolve_allowed_roles(filename, doc_meta_map)
        if not allowed_roles:
            skipped_unconfigured.append(filename)
            msg = f"SKIPPED (Fail-Closed RBAC): '{filename}' has no configured access policy in doc_metadata.json."
            logger.warning(msg)
            print(msg)
            continue

        meta = doc_meta_map.get(filename, {})
        access_level = meta.get("access_level", "restricted")
        department = meta.get("department", "General Policy")
        version = int(meta.get("version", 1))

        filepath = os.path.join(DATA_DIR, filename)
        reader = PdfReader(filepath)
        print(
            f"Loaded {filename} (v{version}, {len(reader.pages)} pages) | "
            f"Access: {access_level} | Roles: {allowed_roles}"
        )

        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            for piece in splitter.split_text(text):
                chunks.append({
                    "chunk_id": chunk_id,
                    "source": filename,
                    "page": page_num,
                    "text": piece.strip(),
                    "access_level": access_level,
                    "allowed_roles": allowed_roles,
                    "department": department,
                    "version": version,
                })
                chunk_id += 1

    return chunks, skipped_unconfigured


def run_ingestion() -> dict:
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    chunks, skipped_unconfigured = extract_and_chunk_pdfs()
    if not chunks:
        raise ValueError("No authorized text chunks extracted from data/ PDFs.")

    print(f"Loading embedding model: {EMBED_MODEL_NAME}...")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path = os.path.join(VECTORSTORE_DIR, "faiss.index")
    chunks_path = os.path.join(VECTORSTORE_DIR, "chunks.json")

    faiss.write_index(index, index_path)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print("\n--- Ingestion Complete (Fail-Closed RBAC + Versioning Enabled) ---")
    print(f"Total chunks indexed      : {len(chunks)}")
    print(f"Skipped unconfigured PDFs : {skipped_unconfigured}")
    print(f"Embedding dimension       : {dim}")
    print(f"FAISS index saved to      : {index_path}")
    print(f"Metadata saved to         : {chunks_path}")

    return {
        "indexed_chunks": len(chunks),
        "skipped_unconfigured": skipped_unconfigured,
    }


def ensure_index_exists() -> bool:
    """RAG #5: Auto-build FAISS index & chunk metadata on startup if missing (e.g., fresh Docker volume)."""
    index_path = os.path.join(VECTORSTORE_DIR, "faiss.index")
    chunks_path = os.path.join(VECTORSTORE_DIR, "chunks.json")
    if not (os.path.exists(index_path) and os.path.exists(chunks_path)):
        print("Vectorstore missing — auto-building index on startup...")
        run_ingestion()
        return True
    return False


if __name__ == "__main__":
    run_ingestion()