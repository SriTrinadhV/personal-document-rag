import sys

sys.stdout.reconfigure(encoding="utf-8")

from google import genai

from test_retrieval import get_collection, get_question, embed_question, TOP_K
from test_document_embeddings import get_api_key
from test_gemini import MODEL_NAME as GENERATION_MODEL

SYSTEM_INSTRUCTIONS = (
    "You are answering a question using only the provided document context. "
    "Answer using only the information in the context below. "
    "If the answer cannot be found in the context, clearly say so instead of guessing. "
    "Do not invent facts that are not present in the context."
)


def retrieve_chunks(collection, query_embedding, question):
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

    chunks = []
    for doc, meta, distance in zip(documents, metadatas, distances):
        chunks.append({
            "text": doc,
            "page": meta.get("page"),
            "chunk_number": meta.get("chunk_number"),
            "distance": distance,
        })
    return chunks


def build_context(chunks):
    parts = []
    for chunk in chunks:
        parts.append(
            f"[Page {chunk['page']}, Chunk {chunk['chunk_number']}]\n{chunk['text']}"
        )
    return "\n\n".join(parts)


def build_prompt(question, context):
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def generate_answer(api_key, question, context):
    client = genai.Client(api_key=api_key)
    prompt = build_prompt(question, context)

    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
    except Exception as e:
        print(f"Error: Gemini generation request failed. {e}")
        sys.exit(1)

    if not response.text:
        print("Error: Gemini returned an empty response.")
        sys.exit(1)

    return response.text


def main():
    api_key = get_api_key()  # exits with a clear message if GEMINI_API_KEY is missing
    collection, count = get_collection()  # exits if DB/collection missing or empty

    print(f"Connected to collection ({count} records).")

    question = get_question()  # exits if question is empty
    query_embedding = embed_question(api_key, question)  # exits on embedding failure

    chunks = retrieve_chunks(collection, query_embedding, question)
    if not chunks:
        print("No relevant chunks were found for this question.")
        sys.exit(1)

    context = build_context(chunks)
    answer = generate_answer(api_key, question, context)

    print()
    print(f"Question: {question}")
    print()
    print("Answer:")
    print(answer)
    print()
    print("Sources used:")
    for chunk in chunks:
        print(f"  - Page {chunk['page']}, Chunk {chunk['chunk_number']} (distance: {chunk['distance']:.4f})")


if __name__ == "__main__":
    main()
