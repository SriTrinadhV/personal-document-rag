"""Centralized configuration for the Personal Document RAG app.

All constants here match what the test_*.py learning scripts already use,
so the ChromaDB database and embeddings they created stay compatible.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "document_chunks"

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3


def get_api_key():
    """Loads .env and returns the Gemini API key, or raises if it's missing."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set it in your .env file before running this app."
        )
    return api_key
