"""Minimal Flask web interface on top of the existing RAG pipeline in app/.

Reuses the same functions the terminal app (main.py) uses, so both stay in
sync with the same ChromaDB database and Gemini setup. This file adds no new
RAG logic of its own -- it only handles HTTP requests, file upload, and
translating errors from app/ into JSON responses for the page.
"""

import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from app.config import DATA_DIR, get_api_key
from app.document_loader import extract_pages, find_pdf
from app.chunking import build_chunks
from app.embeddings import get_client as get_embedding_client, embed_query
from app.vector_store import get_client as get_db_client, get_existing_collection, reset_collection, ingest_chunks
from app.retrieval import query_top_chunks
from app.rag import build_context, generate_answer

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB, generous for a personal PDF

# Simple in-memory state -- this app is meant for one local user at a time,
# so a global dict is enough (no need for sessions/database-backed state).
state = {"filename": None, "collection": None, "ready": False}


def load_existing_index_on_startup():
    """If a document was already indexed (e.g. by main.py or a previous
    web session), pick it up automatically instead of asking to re-upload."""
    db_client = get_db_client()
    collection = get_existing_collection(db_client)
    if collection is not None and collection.count() > 0:
        pdf_path = find_pdf()
        state["filename"] = pdf_path.name if pdf_path else "(unknown document)"
        state["collection"] = collection
        state["ready"] = True


@app.route("/")
def index():
    return render_template("index.html", filename=state["filename"], ready=state["ready"])


@app.route("/upload", methods=["POST"])
def upload():
    uploaded_file = request.files.get("pdf")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"error": "No PDF selected."}), 400

    filename = secure_filename(uploaded_file.filename)
    if not filename.lower().endswith(".pdf"):
        return jsonify({"error": "Unsupported file type. Please upload a PDF."}), 400

    try:
        api_key = get_api_key()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500

    # Keep only one document in data/ at a time, matching the app's
    # single-document design (avoids find_pdf() picking an old file later).
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for old_pdf in DATA_DIR.glob("*.pdf"):
        old_pdf.unlink()

    pdf_path = DATA_DIR / filename
    uploaded_file.save(pdf_path)

    try:
        pages = extract_pages(pdf_path)
        chunks = build_chunks(pages)

        db_client = get_db_client()
        collection = reset_collection(db_client)  # clear previous document's chunks

        embedding_client = get_embedding_client(api_key)
        added, _ = ingest_chunks(collection, embedding_client, chunks, pdf_path.stem)
    except RuntimeError as e:
        state["ready"] = False
        return jsonify({"error": str(e)}), 400

    state["filename"] = filename
    state["collection"] = collection
    state["ready"] = True

    return jsonify({"success": True, "filename": filename, "chunk_count": added})


@app.route("/ask", methods=["POST"])
def ask():
    if not state["ready"] or state["collection"] is None:
        return jsonify({"error": "Please upload a document first."}), 400

    question = (request.json or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "Question cannot be empty."}), 400

    try:
        api_key = get_api_key()
        embedding_client = get_embedding_client(api_key)
        query_embedding = embed_query(embedding_client, question)

        chunks = query_top_chunks(state["collection"], query_embedding)
        if not chunks:
            return jsonify({"answer": "No relevant content was found for this question.", "sources": []})

        context = build_context(chunks)
        answer = generate_answer(embedding_client, question, context)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500

    sources = [
        {"page": c["page"], "chunk_number": c["chunk_number"]}
        for c in chunks
    ]
    return jsonify({"answer": answer, "sources": sources})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    load_existing_index_on_startup()
    app.run(debug=True)
