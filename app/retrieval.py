"""Semantic retrieval from ChromaDB (ported from test_retrieval.py)."""

from app.config import TOP_K


def query_top_chunks(collection, query_embedding, top_k=TOP_K):
    """Returns the top_k most relevant chunks as a list of dicts with
    text, page, chunk_number, and distance."""
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        raise RuntimeError(f"ChromaDB query failed. {e}") from e

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    chunks = []
    for doc, meta, distance in zip(documents, metadatas, distances):
        chunks.append({
            "text": doc,
            "page": meta.get("page"),
            "chunk_number": meta.get("chunk_number"),
            "distance": distance,
        })
    return chunks
