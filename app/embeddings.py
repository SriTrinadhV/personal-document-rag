"""Gemini embedding generation (ported from test_embeddings.py / test_document_embeddings.py).

Both document chunks and user questions are embedded with the same model and
no extra config, so they stay in the same vector space and remain comparable.
"""

from google import genai

from app.config import EMBEDDING_MODEL


def get_client(api_key):
    return genai.Client(api_key=api_key)


def embed_texts(client, texts):
    """Embeds a list of strings and returns a list of vectors, in the same order."""
    try:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
        )
    except Exception as e:
        raise RuntimeError(f"Embedding request failed. {e}") from e

    if not response.embeddings or len(response.embeddings) != len(texts):
        raise RuntimeError("Embedding response did not match the number of texts sent.")

    return [e.values for e in response.embeddings]


def embed_query(client, text):
    """Embeds a single string (e.g. a user question) and returns its vector."""
    return embed_texts(client, [text])[0]
