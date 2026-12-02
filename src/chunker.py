import sys
import json
import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PAGES_PATHS = [
    PROJECT_ROOT / "data/extracted/Artificial Intelligence, Machine Learning, and Deep Learning.pages.json",
    PROJECT_ROOT / "data/extracted/md_mdcg_2019_14_mdr_codes.pages.json",
    PROJECT_ROOT / "data/extracted/md_mdcg_2020_guidance_classification_ivd-md_en.pages.json",
    PROJECT_ROOT / "data/extracted/md_mdcg_2021-14-guidance-ivdr-codes_en_0.pages.json",
    PROJECT_ROOT / "data/extracted/mdcg_2021-24.pages.json",
]
OUTPUT_DIR = PROJECT_ROOT / "data/chunks"

CHUNK_SIZE = 300  
OVERLAP = 50
MIN_SECTION_WORDS = 40 

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)")
SUBHEADING_LEVEL = 5 
BOILERPLATE_MIN_COUNT = 5
RULE_HEADING_RE = re.compile(r"^Rule\s+(\d{1,2})\b")
RULE_RE = re.compile(r"\bRule\s+(\d{1,2})\b")

def find_rules(text):
    numbers = sorted({int(n) for n in RULE_RE.findall(text)})
    return [f"Rule {n}" for n in numbers]

def clean_heading(text):
    text = text.split(" #")[0] 
    text = re.sub(r"<sup>.*?</sup>", "", text)      
    text = re.sub(r"\s+", " ", text.replace("*", "").replace("`", "")).strip("_ ")
    return re.sub(r"\s+General explanation of the rule$", "", text)


def iter_headings(pages):
    for i, page in enumerate(pages):
        in_code = False
        for line in page["text"].splitlines():
            if line.strip().startswith("```"):
                in_code = not in_code
            match = None if in_code else HEADING_RE.match(line.strip())
            yield i, line, (len(match.group(1)), clean_heading(match.group(2))) if match else None


def label_words(pages):
    counts = Counter(h[1] for _, _, h in iter_headings(pages) if h)
    boilerplate = {title for title, n in counts.items() if n >= BOILERPLATE_MIN_COUNT}

    words = []
    heading = subheading = rule = ""

    for i, line, found in iter_headings(pages):
        if found:
            level, title = found
            if title and title not in boilerplate:
                rule_match = RULE_HEADING_RE.match(title)
                if level < SUBHEADING_LEVEL:
                    heading, subheading, rule = title, "", ""
                else:
                    subheading = title
                    if rule_match:
                        rule = f"Rule {int(rule_match.group(1))}"
                    elif level == SUBHEADING_LEVEL:
                        rule = ""

        for word in line.split():
            words.append({
                "word": word,
                "page": pages[i]["page"],
                "heading": heading,
                "subheading": subheading,
                "rule": rule,
            })
    return words


def split_sections(words):
    sections = []
    key = None
    for w in words:
        new_key = ("rule", w["rule"]) if w["rule"] else (w["heading"], w["subheading"])
        if new_key != key:
            sections.append([])
            key = new_key
        sections[-1].append(w)

    # Merge tiny sections (a lone title, an index letter) into the next one, but never across rules.
    merged = []
    for section in sections:
        prev = merged[-1] if merged else None
        if prev and len(prev) < MIN_SECTION_WORDS and not prev[0]["rule"] and not section[0]["rule"]:
            prev.extend(section)
        else:
            merged.append(section)
    return merged


def make_chunks(pages, source):
    chunks = []
    step = CHUNK_SIZE - OVERLAP

    for section in split_sections(label_words(pages)):
        for part, start in enumerate(range(0, len(section), step)):
            piece = section[start : start + CHUNK_SIZE]
            first = piece[0]
            text = " ".join(w["word"] for w in piece)

            chunks.append({
                "text": text,
                "metadata": {
                    "source": source,
                    "page_number": first["page"],
                    "page_end": piece[-1]["page"],
                    "heading": first["heading"],
                    "subheading": first["subheading"],
                    "rule": first["rule"],
                    "part": part,
                    "chunk_index": len(chunks),
                    "rules": find_rules(text),
                },
            })

            if start + CHUNK_SIZE >= len(section):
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