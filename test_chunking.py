import sys
from pathlib import Path

from pypdf import PdfReader

DATA_DIR = Path(__file__).parent / "data"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def find_pdf():
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"Error: no PDF found in {DATA_DIR}. Add a PDF to the data folder and try again.")
        sys.exit(1)
    return pdfs[0]


def extract_pages(pdf_path):
    """Returns a list of (page_number, page_text) tuples, 1-indexed."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        pages.append((i, page.extract_text() or ""))
    return pages


def find_boundary(text, search_start, search_end):
    """Look for a natural break point (paragraph, then sentence) within the
    given window. Returns the index to cut at, or -1 if none was found."""
    boundary = text.rfind("\n\n", search_start, search_end)
    if boundary != -1:
        return boundary + 2  # cut after the paragraph break

    boundary = text.rfind(". ", search_start, search_end)
    if boundary != -1:
        return boundary + 2  # cut after the sentence-ending period+space

    return -1


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Splits text into overlapping chunks, preferring to cut on paragraph
    or sentence boundaries near the target chunk size."""
    chunks = []
    text_len = len(text)
    start = 0

    while start < text_len:
        target_end = min(start + chunk_size, text_len)

        end = target_end
        if target_end < text_len:
            # Only search the back half of the window so we don't produce
            # a chunk that's much smaller than the target size.
            search_start = start + (chunk_size // 2)
            boundary = find_boundary(text, search_start, target_end)
            if boundary != -1:
                end = boundary

        piece = text[start:end].strip()
        if piece:
            chunks.append((piece, start, end))

        if end >= text_len:
            break

        # Move forward, backing up by the overlap amount, but always
        # making progress so we can't loop forever.
        start = max(end - overlap, start + 1)

    return chunks


def build_chunks(pages):
    """Chunks each page's text independently, so every chunk maps to
    exactly one page number."""
    all_chunks = []
    for page_number, page_text in pages:
        if not page_text.strip():
            continue
        for piece, _, _ in chunk_text(page_text):
            all_chunks.append({
                "page": page_number,
                "text": piece,
                "char_count": len(piece),
            })
    return all_chunks


def main():
    pdf_path = find_pdf()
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

    print(f"Total chunks created: {len(chunks)}")
    print()

    preview_count = min(3, len(chunks))
    for i in range(preview_count):
        chunk = chunks[i]
        print(f"--- Chunk {i + 1} ---")
        print(f"Page: {chunk['page']}")
        print(f"Character count: {chunk['char_count']}")
        print("Text:")
        print(chunk["text"])
        print()


if __name__ == "__main__":
    main()
