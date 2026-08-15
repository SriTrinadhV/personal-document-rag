"""Persistent ChromaDB storage with duplicate-safe ingestion
(ported from test_vector_store.py). Uses the same database path and
collection name as the test scripts, so existing indexed data is reused."""

import chromadb

from app.config import DB_DIR, COLLECTION_NAME
from app.embeddings import embed_texts


def get_client():
    try:
        return chromadb.PersistentClient(path=str(DB_DIR))
    except Exception as e:
        raise RuntimeError(f"Failed to connect to ChromaDB at {DB_DIR}. {e}") from e


def get_existing_collection(client):
    """Returns the collection only if it already exists, otherwise None.
    Does not create anything as a side effect."""
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception:
        return None


def get_or_create_collection(client):
    try:
        return client.get_or_create_collection(name=COLLECTION_NAME)
    except Exception as e:
        raise RuntimeError(f"Failed to open or create ChromaDB collection '{COLLECTION_NAME}'. {e}") from e


def reset_collection(client):
    """Deletes the collection if it exists and creates a fresh, empty one.
    Used when a new document is uploaded, so chunks from a previous
    document can't mix with the new one."""
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass  # collection didn't exist yet, nothing to delete

    return get_or_create_collection(client)


def build_chunk_id(pdf_stem, chunk):
    """Deterministic ID so re-ingesting the same document maps to the same
    records instead of creating duplicates."""
    return f"{pdf_stem}_p{chunk['page']}_c{chunk['chunk_number']}"


def ingest_chunks(collection, gen_client, chunks, pdf_stem):
    """Adds chunks that aren't already stored (matched by deterministic ID).
    Returns (added_count, skipped_count)."""
    for chunk in chunks:
        chunk["id"] = build_chunk_id(pdf_stem, chunk)
    all_ids = [c["id"] for c in chunks]

    try:
        existing = collection.get(ids=all_ids)
        existing_ids = set(existing["ids"])
    except Exception as e:
        raise RuntimeError(f"Failed to check for existing records in ChromaDB. {e}") from e

    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        return 0, len(chunks)

    embeddings = embed_texts(gen_client, [c["text"] for c in new_chunks])

    try:
        collection.add(
            ids=[c["id"] for c in new_chunks],
            documents=[c["text"] for c in new_chunks],
            embeddings=embeddings,
            metadatas=[
                {"page": c["page"], "chunk_number": c["chunk_number"]}
                for c in new_chunks
            ],
        )
    except Exception as e:
        raise RuntimeError(f"Failed to store records in ChromaDB. {e}") from e

    return len(new_chunks), len(chunks) - len(new_chunks)
