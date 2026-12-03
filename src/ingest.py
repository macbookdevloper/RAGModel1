import sys
from pathlib import Path

from chunker import make_chunks
from loader import extract_pages
from mongo_store import save_book, save_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def ingest_book(pdf_path):
    pdf = Path(pdf_path).expanduser().resolve()
    if not pdf.exists():
        print("PDF Not Found:", pdf)
        return

    pages = extract_pages(pdf)
    chunks = make_chunks(pages, pdf.name)
    book_id = save_book(pdf.name, len(pages))
    count = save_chunks(book_id, chunks)
    print(f"{pdf.name}: {len(pages)} pages, {count} chunks saved (book_id={book_id})")


def main():
    paths = sys.argv[1:] or sorted(DATA_DIR.glob("*.pdf"))
    for path in paths:
        ingest_book(path)


if __name__ == "__main__":
    main()
