import sys

sys.stdout.reconfigure(encoding="utf-8")

import chromadb
from google import genai

from test_vector_store import DB_DIR, COLLECTION_NAME
from test_document_embeddings import get_api_key
from test_embeddings import EMBEDDING_MODEL

TOP_K = 3


def get_collection():
    if not DB_DIR.exists():
        print(f"Error: no ChromaDB database found at {DB_DIR}. Run test_vector_store.py first.")
        sys.exit(1)

    try:
        db_client = chromadb.PersistentClient(path=str(DB_DIR))
    except Exception as e:
        print(f"Error: failed to connect to ChromaDB. {e}")
        sys.exit(1)

    try:
        # get_collection (not get_or_create_collection) so a missing
        # collection raises instead of silently creating an empty one.
        collection = db_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        print(f"Error: collection '{COLLECTION_NAME}' does not exist. Run test_vector_store.py first.")
        sys.exit(1)

    count = collection.count()
    if count == 0:
        print(f"Error: collection '{COLLECTION_NAME}' exists but contains no records. Run test_vector_store.py first.")
        sys.exit(1)

    return collection, count


def get_question():
    question = input("Enter your question: ").strip()
    if not question:
        print("Error: question cannot be empty.")
        sys.exit(1)
    return question


def embed_question(api_key, question):
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=question,
        )
    except Exception as e:
        print(f"Error: embedding request failed. {e}")
        sys.exit(1)

    if not response.embeddings:
        print("Error: embedding response was empty.")
        sys.exit(1)

    return response.embeddings[0].values


def main():
    api_key = get_api_key()  # exits with a clear message if GEMINI_API_KEY is missing
    collection, count = get_collection()

    print(f"Connected to collection '{COLLECTION_NAME}' ({count} records) at {DB_DIR}")

    question = get_question()
    query_embedding = embed_question(api_key, question)

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        print(f"Error: ChromaDB query failed. {e}")
        sys.exit(1)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not documents:
        print("No matching chunks were found.")
        return

    print()
    print(f"Top {len(documents)} result(s) for: \"{question}\"")
    print()
    for rank, (doc, meta, distance) in enumerate(zip(documents, metadatas, distances), start=1):
        preview = doc[:200].replace("\n", " ").strip()
        print(f"--- Rank {rank} ---")
        print(f"Chunk number: {meta.get('chunk_number')}")
        print(f"Page: {meta.get('page')}")
        print(f"Distance (lower = more similar, ChromaDB default L2): {distance:.4f}")
        print(f"Preview: {preview}...")
        print()


if __name__ == "__main__":
    main()
