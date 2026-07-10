"""Central configuration for the RAG project.

Loads environment variables from the project-level `.env` and exposes every
path, model name and tuning constant in one place, so `ingest.py`, `answer.py`
and `app.py` all agree on the same values. Change a setting here and it takes
effect everywhere — no more constants drifting apart across modules.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root regardless of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

# --- Ollama server + models ---
OLLAMA_BASE_URL = os.getenv("URL_BASE_OLLAMA", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("MODEL_NAME_OLLAMA_EMBEDDING", "nomic-embed-text")
CHAT_MODEL = os.getenv("MODEL_NAME_OLLAMA_MISTRAL", "mistral:instruct")

# --- Paths ---
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "data" / "knowledge-base"
DB_PATH = str(PROJECT_ROOT / "db")
COLLECTION_NAME = "docs"

# --- Ingestion (ingest.py) ---
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 200
BATCH_SIZE = 64  # batches keep memory steady and let Ollama parallelize

# --- Retrieval / rerank (answer.py) ---
# Bigger numbers = better recall but slower. We run two queries (original +
# rewritten) and merge, so the pool before reranking can hold up to
# 2 * RETRIEVAL_K unique chunks.
RETRIEVAL_K = 10   # chunks pulled per query from Chroma
RERANK_POOL = 12   # cap on the merged pool fed to the LLM reranker
FINAL_K = 6        # how many end up in the final prompt
