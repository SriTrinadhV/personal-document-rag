"""Text chunking with page metadata and natural-boundary splitting
(ported from test_chunking.py)."""

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def find_boundary(text, search_start, search_end):
    """Looks for a natural break point (paragraph, then sentence) within the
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
            chunks.append(piece)

        if end >= text_len:
            break

        # Move forward, backing up by the overlap amount, but always
        # making progress so we can't loop forever.
        start = max(end - overlap, start + 1)

    return chunks


def build_chunks(pages):
    """Chunks each page's text independently, so every chunk maps to exactly
    one page number, and assigns a sequential chunk_number to each."""
    all_chunks = []
    for page_number, page_text in pages:
        if not page_text.strip():
            continue
        for piece in chunk_text(page_text):
            all_chunks.append({
                "text": piece,
                "page": page_number,
                "char_count": len(piece),
            })

    for i, chunk in enumerate(all_chunks, start=1):
        chunk["chunk_number"] = i

    return all_chunks
