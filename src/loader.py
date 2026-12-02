import sys
import json
from pathlib import Path
import pymupdf4llm

PDF_PATHS = [
    "data/Artificial Intelligence, Machine Learning, and Deep Learning.pdf",
    "data/mdcg_2021-24.pdf",
    "data/md_mdcg_2019_14_mdr_codes.pdf",
    "data/md_mdcg_2020_guidance_classification_ivd-md_en.pdf",
    "data/md_mdcg_2021-14-guidance-ivdr-codes_en_0.pdf",
]

OUTPUT_DIR = "data/extracted"


def extract_pdf(pdf_path, output_dir):
    pdf = Path(pdf_path).expanduser()


    if not pdf.exists():
        print("PDF Not Found:", pdf)
        return

    chunks = pymupdf4llm.to_markdown(str(pdf), page_chunks=True)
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


if __name__ == "__main__":
    
    paths = sys.argv[1:] if len(sys.argv) > 1 else PDF_PATHS
    for path in paths:
        extract_pdf(path, OUTPUT_DIR)