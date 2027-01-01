# Enterprise Policy & Compliance RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system designed for grounded Q&A over enterprise financial and compliance policy documents (AML Transaction Monitoring & Corporate Card Risk). Built with local semantic embeddings, FAISS vector search, two-layer anti-hallucination guardrails, inline page citations, and an automated evaluation pipeline.

## Key Features
- **Grounded Q&A with Inline Citations:** Every answer cites exact source documents and page numbers (`[Filename, Page X]`).
- **Two-Layer Anti-Hallucination Guardrail:**
  1. *Pre-LLM Similarity Threshold:* Abstains before calling the LLM if the top cosine similarity score falls below the configured threshold (saving latency and API cost).
  2. *Strict Prompt Grounding:* Instructs the LLM to rely solely on retrieved context and refuse out-of-scope queries.
- **Dynamic PDF Ingestion:** Upload new PDFs directly via the Streamlit sidebar to re-chunk, embed, and rebuild the FAISS index live.
- **Automated Evaluation Pipeline (`evaluate.py`):** Evaluates retrieval quality, factual accuracy, citation compliance, guardrail abstention rate, and latency across in-scope, multi-page, and out-of-scope queries.

## Architecture
```text
PDF Policies --> pypdf Extraction --> Recursive Chunking (600 chars, 100 overlap)
                                             |
                                             v
                              all-MiniLM-L6-v2 Embeddings (384-dim, normalized)
                                             |
                                             v
                                 FAISS IndexFlatIP (Cosine Similarity)
                                             |
User Query --> Top-K Retrieval --> Guardrail 1 (Score Threshold) --> Gemini API (Grounded Prompt) --> Cited Answer + Metrics
```

## Evaluation Scorecard (10 Golden Test Cases)
| Metric | Score |
| :--- | :--- |
| **Retrieval Hit Rate @4** | 100.0% (7/7) |
| **Fact / Keyword Accuracy** | 100.0% (7/7) |
| **Citation Compliance** | 100.0% (7/7) |
| **Out-of-Scope Guardrail Rate** | 100.0% (3/3) |
| **Avg Retrieval Latency** | 28.6 ms |
| **Avg End-to-End Latency** | 858.6 ms |

## Tech Stack
- **Language:** Python 3.14
- **Parsing & Chunking:** `pypdf`, `langchain-text-splitters`
- **Embeddings & Vector Store:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`
- **LLM:** Google Gemini (`google-genai` SDK)
- **UI & Deployment:** Streamlit

## Run Locally
1. Clone the repository and activate a virtual environment:
- `git clone https://github.com/Keshav110524/enterprise-rag-assistant.git`
   - `cd enterprise-rag-assistant`
   - `python -m venv venv`
   - `.\venv\Scripts\activate` (Windows)
   - `pip install -r requirements.txt`
2. Create a `.env` file in the root directory:
   - `GEMINI_API_KEY=your_api_key_here`
   - `GEMINI_MODEL=gemini-3.5-flash-lite`
3. Build the FAISS index, run evaluation, and launch the app:
   - `python ingest.py`
   - `python evaluate.py`
   - `streamlit run app.py`