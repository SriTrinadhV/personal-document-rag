import sys
from pathlib import Path

from pypdf import PdfReader

DATA_DIR = Path(__file__).parent / "data"


def find_pdf():
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"Error: no PDF found in {DATA_DIR}. Add a PDF to the data folder and try again.")
        sys.exit(1)
    return pdfs[0]


def main():
    pdf_path = find_pdf()
    print(f"Loading PDF: {pdf_path.name}")

    try:
        reader = PdfReader(pdf_path)
    except Exception as e:
        print(f"Error: failed to open PDF. {e}")
        sys.exit(1)

    num_pages = len(reader.pages)
    print(f"Number of pages: {num_pages}")

    try:
        full_text = ""
        for page in reader.pages:
            full_text += page.extract_text() or ""
    except Exception as e:
        print(f"Error: text extraction failed. {e}")
        sys.exit(1)

    if not full_text.strip():
        print("Warning: no text could be extracted from this PDF (it may be scanned/image-based).")
        sys.exit(1)

    print("Text preview (first 1000 characters):")
    print(full_text[:1000])


if __name__ == "__main__":
    main()
