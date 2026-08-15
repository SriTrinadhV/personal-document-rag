# Personal Document RAG

A retrieval-augmented generation (RAG) system for personal documents. It lets you ask questions about a PDF and get answers grounded in that document's content, using Gemini for embeddings and generation and a local ChromaDB database for retrieval.

## How it works

```
PDF -> extract text -> chunk with page metadata -> embed chunks -> store in ChromaDB
                                                                        |
question -> embed question -> retrieve top matching chunks -> Gemini answers using only that context
```

## Project structure

- `app/` — the application logic, one module per pipeline stage:
  - `config.py` — shared constants (paths, model names, chunk size) and API key loading
  - `document_loader.py` — finds the PDF in `data/` and extracts text per page
  - `chunking.py` — splits page text into overlapping chunks on natural boundaries
  - `embeddings.py` — generates Gemini embeddings for chunks and questions
  - `vector_store.py` — persistent ChromaDB storage with duplicate-safe ingestion
  - `retrieval.py` — semantic search for the most relevant chunks
  - `rag.py` — builds the grounded prompt and generates the final answer
- `main.py` — terminal interface: indexes the document if needed, then answers questions in a loop
- `data/` — place your PDF here (not tracked in git)
- `chroma_db/` — local persistent vector database (not tracked in git, generated automatically)
- `test_*.py` — standalone learning scripts written while building this project step by step; kept as references and left unchanged by the app refactor

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your Gemini API key.
3. Place a PDF in the `data/` folder.

## Usage

```bash
python main.py
```

On first run (or whenever `data/` has an unindexed PDF), the app ingests and embeds it into ChromaDB. On later runs, it reuses the existing indexed data instead of reprocessing the PDF. Ask questions at the prompt; type `exit` or `quit` to close.

## Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Document Uploaded

![Document Uploaded](screenshots/document-uploaded.png)

### Asking Questions

![Asking Questions](screenshots/question-answer.png)

## Status

Core pipeline complete: PDF ingestion, chunking, embeddings, persistent vector storage, retrieval, and grounded answer generation with source page/chunk citations.
