import os
import sys

from dotenv import load_dotenv
from google import genai

from test_chunking import find_pdf, extract_pages, build_chunks
from test_embeddings import EMBEDDING_MODEL


def get_api_key():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        print("Error: GEMINI_API_KEY is missing. Set it in your .env file before running this script.")
        sys.exit(1)
    return api_key


def load_chunks():
    pdf_path = find_pdf()  # exits with a clear message if no PDF is found in data/
    print(f"Loading PDF: {pdf_path.name}")

    try:
        pages = extract_pages(pdf_path)
    except Exception as e:
        print(f"Error: failed to open or read PDF. {e}")
        sys.exit(1)

    if not any(text.strip() for _, text in pages):
        print("Warning: no text could be extracted from this PDF (it may be scanned/image-based).")
        sys.exit(1)

    chunks = build_chunks(pages)
    # Assign a stable chunk_number so each chunk keeps its position even
    # after embeddings are attached.
    for i, chunk in enumerate(chunks, start=1):
        chunk["chunk_number"] = i

    return chunks


def embed_chunks(client, chunks):
    try:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=[chunk["text"] for chunk in chunks],
        )
    except Exception as e:
        print(f"Error: embedding request failed. {e}")
        sys.exit(1)

    if not response.embeddings or len(response.embeddings) != len(chunks):
        print("Error: embedding response did not match the number of chunks sent.")
        sys.exit(1)

    # response.embeddings is ordered the same as the input list, so zipping
    # by position keeps each embedding tied to its originating chunk.
    for chunk, embedding in zip(chunks, response.embeddings):
        chunk["embedding"] = embedding.values

    return chunks


def main():
    api_key = get_api_key()
    chunks = load_chunks()

    client = genai.Client(api_key=api_key)
    chunks = embed_chunks(client, chunks)

    print()
    print(f"Total chunks processed: {len(chunks)}")
    print(f"Total embeddings generated: {len(chunks)}")
    print(f"Embedding dimension: {len(chunks[0]['embedding'])}")
    print()

    first = chunks[0]
    print("--- First chunk preview ---")
    print(f"Chunk number: {first['chunk_number']}")
    print(f"Page: {first['page']}")
    print(f"Character count: {first['char_count']}")
    print(f"Text preview: {first['text'][:200]}...")
    print(f"Embedding dimension: {len(first['embedding'])}")
    print(f"First 5 embedding values: {first['embedding'][:5]}")


if __name__ == "__main__":
    main()
