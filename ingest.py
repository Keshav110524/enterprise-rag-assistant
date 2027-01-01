import os
import json
import glob
import numpy as np
import faiss
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def extract_pages_from_pdf(pdf_path):
    """Extract text page-by-page while keeping filename and page number."""
    reader = PdfReader(pdf_path)
    filename = os.path.basename(pdf_path)
    pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned_text = " ".join(text.split())
        if cleaned_text:
            pages.append({
                "source": filename,
                "page": page_num,
                "text": cleaned_text,
            })
    return pages


def chunk_pages(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split pages into overlapping chunks while preserving source citations."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    chunk_id = 0
    for item in pages:
        split_texts = splitter.split_text(item["text"])
        for text in split_texts:
            chunks.append({
                "chunk_id": chunk_id,
                "source": item["source"],
                "page": item["page"],
                "text": text,
            })
            chunk_id += 1
    return chunks


def build_and_save_index(chunks, vectorstore_dir=VECTORSTORE_DIR):
    """Embed chunks locally and save FAISS index + chunk metadata."""
    os.makedirs(vectorstore_dir, exist_ok=True)

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,  # Normalizing turns Inner Product into Cosine Similarity
        show_progress_bar=True,
    )
    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    index_path = os.path.join(vectorstore_dir, "faiss.index")
    chunks_path = os.path.join(vectorstore_dir, "chunks.json")

    faiss.write_index(index, index_path)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print("\n--- Ingestion Complete ---")
    print(f"Total chunks indexed : {len(chunks)}")
    print(f"Embedding dimension  : {dimension}")
    print(f"FAISS index saved to : {index_path}")
    print(f"Metadata saved to    : {chunks_path}")


def run_ingestion(data_dir=DATA_DIR, vectorstore_dir=VECTORSTORE_DIR):
    pdf_files = sorted(glob.glob(os.path.join(data_dir, "*.pdf")))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found inside '{data_dir}/'.")

    all_pages = []
    for pdf_path in pdf_files:
        pages = extract_pages_from_pdf(pdf_path)
        print(f"Loaded {os.path.basename(pdf_path)} ({len(pages)} pages)")
        all_pages.extend(pages)

    chunks = chunk_pages(all_pages)
    build_and_save_index(chunks, vectorstore_dir=vectorstore_dir)


if __name__ == "__main__":
    run_ingestion()