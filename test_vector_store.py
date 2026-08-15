import sys
from pathlib import Path

import chromadb
from google import genai

from test_chunking import find_pdf
from test_document_embeddings import get_api_key, load_chunks, embed_chunks

DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "document_chunks"


def build_chunk_id(pdf_stem, chunk):
    """Deterministic ID so re-running the script on the same document
    maps to the same records instead of creating new ones."""
    return f"{pdf_stem}_p{chunk['page']}_c{chunk['chunk_number']}"


def main():
    api_key = get_api_key()  # exits with a clear message if GEMINI_API_KEY is missing

    pdf_path = find_pdf()  # exits with a clear message if no PDF is found in data/
    pdf_stem = pdf_path.stem

    chunks = load_chunks()  # re-locates + extracts + chunks the PDF; exits on failure

    try:
        db_client = chromadb.PersistentClient(path=str(DB_DIR))
        collection = db_client.get_or_create_collection(name=COLLECTION_NAME)
    except Exception as e:
        print(f"Error: failed to initialize ChromaDB. {e}")
        sys.exit(1)

    for chunk in chunks:
        chunk["id"] = build_chunk_id(pdf_stem, chunk)
    all_ids = [c["id"] for c in chunks]

    try:
        existing = collection.get(ids=all_ids)
        existing_ids = set(existing["ids"])
    except Exception as e:
        print(f"Error: failed to check for existing records in ChromaDB. {e}")
        sys.exit(1)

    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print(f"All {len(chunks)} chunks already exist in the collection (matched by ID). "
              f"Skipping embedding and insert to avoid duplicates.")
    else:
        print(f"{len(existing_ids)} chunk(s) already stored; embedding {len(new_chunks)} new chunk(s)...")

        gen_client = genai.Client(api_key=api_key)
        new_chunks = embed_chunks(gen_client, new_chunks)  # attaches 'embedding'; exits on API failure

        try:
            collection.add(
                ids=[c["id"] for c in new_chunks],
                documents=[c["text"] for c in new_chunks],
                embeddings=[c["embedding"] for c in new_chunks],
                metadatas=[
                    {"page": c["page"], "chunk_number": c["chunk_number"]}
                    for c in new_chunks
                ],
            )
        except Exception as e:
            print(f"Error: failed to store records in ChromaDB. {e}")
            sys.exit(1)

    # Re-open a fresh client/collection handle to verify data actually persisted to disk.
    try:
        verify_client = chromadb.PersistentClient(path=str(DB_DIR))
        verify_collection = verify_client.get_or_create_collection(name=COLLECTION_NAME)
        stored_count = verify_collection.count()
    except Exception as e:
        print(f"Error: failed to verify the persisted ChromaDB collection. {e}")
        sys.exit(1)

    print()
    print(f"Collection name: {COLLECTION_NAME}")
    print(f"Number of chunks stored: {stored_count}")
    print(f"Database location: {DB_DIR}")

    example = verify_collection.get(ids=[chunks[0]["id"]], include=["metadatas", "documents"])
    if example["ids"]:
        print()
        print("Example record:")
        print(f"  ID: {example['ids'][0]}")
        print(f"  Metadata: {example['metadatas'][0]}")
        print(f"  Document preview: {example['documents'][0][:150]}...")


if __name__ == "__main__":
    main()
