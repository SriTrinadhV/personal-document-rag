import sys

sys.stdout.reconfigure(encoding="utf-8")

from app.config import get_api_key
from app.document_loader import find_pdf, extract_pages
from app.chunking import build_chunks
from app.embeddings import get_client as get_embedding_client, embed_query
from app.vector_store import get_client as get_db_client, get_existing_collection, get_or_create_collection, ingest_chunks
from app.retrieval import query_top_chunks
from app.rag import build_context, generate_answer


def ensure_collection_ready(api_key):
    """Implements the explicit startup behavior:
    1. If indexed chunks already exist, reuse them.
    2. Otherwise, ingest the PDF in data/ if one exists.
    3. Otherwise, fail with a clear message telling the user what to do.
    """
    db_client = get_db_client()
    collection = get_existing_collection(db_client)

    if collection is not None and collection.count() > 0:
        print(f"Found existing indexed document ({collection.count()} chunks). Reusing it.")
        return collection

    pdf_path = find_pdf()
    if pdf_path is None:
        raise RuntimeError(
            "No indexed document found, and no PDF was found in the data/ folder. "
            "Add a PDF to data/ and restart the application."
        )

    print(f"No indexed data found. Ingesting '{pdf_path.name}'... this calls the Gemini embedding API and may take a moment.")

    pages = extract_pages(pdf_path)
    chunks = build_chunks(pages)

    collection = get_or_create_collection(db_client)
    embedding_client = get_embedding_client(api_key)
    added, skipped = ingest_chunks(collection, embedding_client, chunks, pdf_path.stem)

    print(f"Ingestion complete: {added} chunk(s) embedded and stored, {skipped} already present.")
    return collection


def answer_question(api_key, collection, question):
    embedding_client = get_embedding_client(api_key)
    query_embedding = embed_query(embedding_client, question)

    chunks = query_top_chunks(collection, query_embedding)
    if not chunks:
        print("No relevant chunks were found for this question.")
        return

    context = build_context(chunks)
    answer = generate_answer(embedding_client, question, context)

    print()
    print("Answer:")
    print(answer)
    print()
    print("Sources used:")
    for chunk in chunks:
        print(f"  - Page {chunk['page']}, Chunk {chunk['chunk_number']} (distance: {chunk['distance']:.4f})")


def main():
    try:
        api_key = get_api_key()
        collection = ensure_collection_ready(api_key)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print()
    print("Personal Document RAG is ready. Ask a question, or type 'exit'/'quit' to close.")

    while True:
        question = input("\nYour question: ").strip()

        if question.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        if not question:
            print("Error: question cannot be empty. Try again.")
            continue

        try:
            answer_question(api_key, collection, question)
        except RuntimeError as e:
            print(f"Error: {e}")
            print("You can try asking again.")


if __name__ == "__main__":
    main()
