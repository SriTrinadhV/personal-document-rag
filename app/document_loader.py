"""PDF discovery and text extraction (ported from test_document_loader.py / test_chunking.py)."""

from pypdf import PdfReader

from app.config import DATA_DIR


def find_pdf():
    """Returns the path to the first PDF found in data/, or None if there isn't one."""
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    return pdfs[0] if pdfs else None


def extract_pages(pdf_path):
    """Returns a list of (page_number, page_text) tuples, 1-indexed.

    Raises RuntimeError if the PDF can't be opened or read.
    """
    try:
        reader = PdfReader(pdf_path)
        pages = [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    except Exception as e:
        raise RuntimeError(f"Failed to open or read PDF '{pdf_path.name}'. {e}") from e

    if not any(text.strip() for _, text in pages):
        raise RuntimeError(
            f"No text could be extracted from '{pdf_path.name}' (it may be scanned/image-based)."
        )

    return pages
