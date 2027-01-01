import os
import json
import faiss
import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

DEFAULT_META = {
    "access_level": "employee",
    "allowed_roles": ["analyst", "manager", "executive"],
    "department": "General Policy",
}


def load_doc_metadata():
    meta_path = os.path.join(DATA_DIR, "doc_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def extract_and_chunk_pdfs():
    doc_meta_map = load_doc_metadata()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    chunk_id = 0
    pdf_files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))

    for filename in pdf_files:
        filepath = os.path.join(DATA_DIR, filename)
        reader = PdfReader(filepath)
        meta = doc_meta_map.get(filename, DEFAULT_META)
        print(f"Loaded {filename} ({len(reader.pages)} pages) | Access: {meta['access_level']}")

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
                    "access_level": meta["access_level"],
                    "allowed_roles": meta["allowed_roles"],
                    "department": meta["department"],
                })
                chunk_id += 1

    return chunks


def run_ingestion():
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    chunks = extract_and_chunk_pdfs()
    if not chunks:
        raise ValueError("No text chunks extracted from data/ PDFs.")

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

    print("\n--- Ingestion Complete (v2 Metadata Enabled) ---")
    print(f"Total chunks indexed : {len(chunks)}")
    print(f"Embedding dimension  : {dim}")
    print(f"FAISS index saved to : {index_path}")
    print(f"Metadata saved to    : {chunks_path}")


if __name__ == "__main__":
    run_ingestion()