import re
from collections import Counter

CHUNK_SIZE = 300
OVERLAP = 50
MIN_SECTION_WORDS = 40

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)")
SUBHEADING_LEVEL = 5
BOILERPLATE_MIN_COUNT = 5


def clean_heading(text):
    text = text.split(" #")[0]
    text = re.sub(r"<sup>.*?</sup>", "", text)
    return re.sub(r"\s+", " ", text.replace("*", "").replace("`", "")).strip("_ ")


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
    heading = subheading = ""
    for i, line, found in iter_headings(pages):
        if found:
            level, title = found
            if title and title not in boilerplate:
                if level < SUBHEADING_LEVEL:
                    heading, subheading = title, ""
                else:
                    subheading = title

        for word in line.split():
            words.append({
                "word": word,
                "page": pages[i]["page"],
                "heading": heading,
                "subheading": subheading,
            })
    return words


def split_sections(words):
    sections = []
    key = None
    for w in words:
        new_key = (w["heading"], w["subheading"])
        if new_key != key:
            sections.append([])
            key = new_key
        sections[-1].append(w)

    merged = []
    for section in sections:
        if merged and len(merged[-1]) < MIN_SECTION_WORDS:
            merged[-1].extend(section)
        else:
            merged.append(section)
    return merged


def make_chunks(pages, source):
    chunks = []
    step = CHUNK_SIZE - OVERLAP

    for section in split_sections(label_words(pages)):
        for start in range(0, len(section), step):
            piece = section[start : start + CHUNK_SIZE]
            first = piece[0]
            chunks.append({
                "text": " ".join(w["word"] for w in piece),
                "metadata": {
                    "source": source,
                    "page_number": first["page"],
                    "heading": first["heading"],
                    "subheading": first["subheading"],
                },
            })
            if start + CHUNK_SIZE >= len(section):
                break

    return chunks
