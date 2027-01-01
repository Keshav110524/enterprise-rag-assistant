FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

# RAG #5: Auto-build FAISS index on container start if missing/empty, then start FastAPI
CMD ["sh", "-c", "python -c 'from ingest import ensure_index_exists; ensure_index_exists()' && uvicorn api:app --host 0.0.0.0 --port 8000"]