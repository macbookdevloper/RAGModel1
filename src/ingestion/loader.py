import sys
import json
from pathlib import Path
import pymupdf4llm

PDF_PATH = "/Users/akmalali/Documents/Artificial Intelligence, Machine Learning, and Deep Learning.pdf"
OUTPUT_DIR = "data/extracted"


def extract_pdf(pdf_path, output_dir):
    pdf = Path(pdf_path).expanduser()


    if not pdf.exists():
        print("PDF Not Found:", pdf)
        return

    chunks = pymupdf4llm.to_markdown(str(pdf), page_chunks=True)
    print("chunks",chunks)
    pages = []
    for chunk in chunks:
        pages.append({
            "page": chunk["metadata"]["page_number"],
            "text": chunk["text"],
        })

    full_text = "\n\n".join(p["text"] for p in pages)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    md_file = out / f"{pdf.stem}.md"
    md_file.write_text(full_text, encoding="utf-8")

    json_file = out / f"{pdf.stem}.pages.json"
    json_file.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Done!")
    print("Markdown  :", md_file)
    print("Pages JSON:", json_file)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else PDF_PATH
    extract_pdf(path, OUTPUT_DIR)