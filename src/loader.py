import pymupdf4llm


def extract_pages(pdf_path):
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    return [{"page": p["metadata"]["page_number"], "text": p["text"]} for p in pages]
