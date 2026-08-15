import math
import os
import sys

from dotenv import load_dotenv
from google import genai

EMBEDDING_MODEL = "gemini-embedding-001"

SENTENCES = [
    "George Mason University is located in Fairfax, Virginia.",
    "Where is GMU located?",
    "How do I bake a chocolate cake?",
]


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def main():
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        print("Error: GEMINI_API_KEY is missing. Set it in your .env file before running this script.")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=SENTENCES,
    )

    embeddings = [e.values for e in response.embeddings]

    for i, emb in enumerate(embeddings, start=1):
        print(f"Sentence {i} embedding dimension: {len(emb)}")

    sim_1_2 = cosine_similarity(embeddings[0], embeddings[1])
    sim_1_3 = cosine_similarity(embeddings[0], embeddings[2])

    print(f"Cosine similarity (Sentence 1 vs Sentence 2 - related): {sim_1_2:.4f}")
    print(f"Cosine similarity (Sentence 1 vs Sentence 3 - unrelated): {sim_1_3:.4f}")


if __name__ == "__main__":
    main()
