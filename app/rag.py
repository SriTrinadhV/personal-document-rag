"""Grounded answer generation with Gemini (ported from test_rag.py)."""

from app.config import GENERATION_MODEL

SYSTEM_INSTRUCTIONS = (
    "You are answering a question using only the provided document context. "
    "Answer using only the information in the context below. "
    "If the answer cannot be found in the context, clearly say so instead of guessing. "
    "Do not invent facts that are not present in the context."
)


def build_context(chunks):
    parts = []
    for chunk in chunks:
        parts.append(f"[Page {chunk['page']}, Chunk {chunk['chunk_number']}]\n{chunk['text']}")
    return "\n\n".join(parts)


def build_prompt(question, context):
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def generate_answer(client, question, context):
    prompt = build_prompt(question, context)

    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
    except Exception as e:
        raise RuntimeError(f"Gemini generation request failed. {e}") from e

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text
