import sys
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add the pages.json file of every PDF in this list.
PAGES_PATHS = [
    PROJECT_ROOT / "data/extracted/Artificial Intelligence, Machine Learning, and Deep Learning.pages.json",
]
OUTPUT_DIR = PROJECT_ROOT / "data/chunks"

CHUNK_SIZE = 200  
OVERLAP = 40 

HEADING_RE = re.compile(r"^#{1,6}\s+(.+)")

def make_chunks(pages, source):

    words = []
    heading = ""

    for page in pages:
        for line in page["text"].splitlines():
            match = HEADING_RE.match(line.strip())
            if match:
                heading = match.group(1).strip("*_ ")

            for word in line.split():
                words.append({"word": word, "page": page["page"], "heading": heading})

    step = CHUNK_SIZE - OVERLAP
    chunks = []

    for start in range(0, len(words), step):
        piece = words[start : start + CHUNK_SIZE]
        first = piece[0]

        chunks.append({
            "text": " ".join(w["word"] for w in piece),
            "metadata": {
                "source": source,
                "page_number": first["page"],
                "heading": first["heading"],
                "chunk_index": len(chunks),
            },
        })

        if start + CHUNK_SIZE >= len(words):
            break

    return chunks


def main(pages_path):
    file = Path(pages_path).expanduser().absolute()
    if not file.exists():
        print("File Not Found:", file)
        return

    pages = json.loads(file.read_text(encoding="utf-8"))


    name = file.name.removesuffix(".pages.json")
    source = name + ".pdf"

    chunks = make_chunks(pages, source)

    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    out_file = out / f"{name}.chunks.json"
    out_file.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{len(chunks)} Chunks Created (size={CHUNK_SIZE}, overlap={OVERLAP})")
    print("Saved:", out_file)


if __name__ == "__main__":
    paths = sys.argv[1:] if len(sys.argv) > 1 else PAGES_PATHS
    for path in paths:
        main(path)