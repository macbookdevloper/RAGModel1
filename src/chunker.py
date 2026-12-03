import re
from collections import Counter

import config

CHUNK_SIZE = 300
OVERLAP = 50
MIN_SECTION_WORDS = 40

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)")
SUBHEADING_LEVEL = 5
BOILERPLATE_MIN_COUNT = 5

MDR_RULE_HEADING_RE = re.compile(r"^Rule\s+(\d{1,2})\b")
IVDR_RULE_START_RE = re.compile(
    r"^Rule\s+(\d)(?:\s*\(?((?-i:[a-m]))\)?(?=[\s;,.:]|$))?\s*[;,]?\s*(?:(first|second|third)\s+indent)?",
    re.IGNORECASE,
)
IVDR_SUB_RULE_HEADING_RE = re.compile(r"^\(([a-m])\)\s")
INDENT_ORDER = {"first": 1, "second": 2, "third": 3}
NO_RULE = (None, None, (0, 0))
RULES_ENDED = (None, None, (99, 0))


def clean_heading(text):
    text = text.split(" #")[0]
    text = re.sub(r"<sup>.*?</sup>", "", text)
    return re.sub(r"\s+", " ", text.replace("*", "").replace("`", "")).strip("_ ")


def clean_line(line):
    text = re.sub(r"</?mark>", "", line.strip())
    return text.lstrip("#").replace("*", "").replace("_", "").strip()


def iter_headings(pages):
    for i, page in enumerate(pages):
        in_code = False
        for line in page["text"].splitlines():
            if line.strip().startswith("```"):
                in_code = not in_code
            match = None if in_code else HEADING_RE.match(line.strip())
            yield i, line, (len(match.group(1)), clean_heading(match.group(2))) if match else None


def mdr_rule(title):
    match = MDR_RULE_HEADING_RE.match(title)
    return (int(match.group(1)), None, (int(match.group(1)), 0)) if match else None


def ivdr_rule(line):
    match = IVDR_RULE_START_RE.match(clean_line(line))
    if not match:
        return None
    number, letter, indent = int(match.group(1)), match.group(2), match.group(3)
    if letter:
        return sub_rule(number, letter)
    if indent:
        return number, f"{number}({indent.lower()} indent)", (number, INDENT_ORDER[indent.lower()])
    return number, None, (number, 0)


def sub_rule(number, letter):
    return number, f"{number}({letter})", (number, ord(letter) - 96)


def ivdr_heading_rule(title, rule):
    if title.startswith("Annex"):
        return RULES_ENDED
    match = IVDR_SUB_RULE_HEADING_RE.match(title)
    if match and rule[0] is not None:
        return sub_rule(rule[0], match.group(1))
    return ivdr_rule(title)


def move_forward(rule, candidate):
    return candidate if candidate and candidate[2] > rule[2] else rule


def label_words(pages, domain=None):
    counts = Counter(h[1] for _, _, h in iter_headings(pages) if h)
    boilerplate = {title for title, n in counts.items() if n >= BOILERPLATE_MIN_COUNT}

    words = []
    heading = subheading = ""
    rule = NO_RULE
    for i, line, found in iter_headings(pages):
        if found:
            level, title = found
            if title and title not in boilerplate:
                if level < SUBHEADING_LEVEL:
                    heading, subheading = title, ""
                    if domain == "mdr":
                        rule = NO_RULE
                else:
                    subheading = title
                    if domain == "mdr":
                        rule = mdr_rule(title) or (NO_RULE if level == SUBHEADING_LEVEL else rule)
                if domain == "ivdr":
                    rule = move_forward(rule, ivdr_heading_rule(title, rule))

        if domain == "ivdr" and not found:
            rule = move_forward(rule, ivdr_rule(line))

        for word in line.split():
            words.append({
                "word": word,
                "page": pages[i]["page"],
                "heading": heading,
                "subheading": subheading,
                "rule_number": rule[0],
                "sub_rule": rule[1],
            })
    return words


def split_sections(words):
    sections = []
    key = None
    for w in words:
        new_key = (w["heading"], w["subheading"], w["rule_number"], w["sub_rule"])
        if new_key != key:
            sections.append([])
            key = new_key
        sections[-1].append(w)

    merged = []
    for section in sections:
        previous = merged[-1] if merged else None
        same_rule = previous and (previous[0]["rule_number"], previous[0]["sub_rule"]) == (
            section[0]["rule_number"], section[0]["sub_rule"])
        if previous and len(previous) < MIN_SECTION_WORDS and same_rule:
            previous.extend(section)
        else:
            merged.append(section)
    return merged


def find_codes(text, domain):
    prefixes = config.CODE_TYPES.get(domain)
    if not prefixes:
        return []
    pattern = rf"\b({'|'.join(prefixes)})(?:\s|\*|<br>)*(\d{{4}})\b"
    return sorted({f"{prefix} {number}" for prefix, number in re.findall(pattern, text)})


def make_chunks(pages, source):
    domain = config.DOMAIN_BY_SOURCE.get(source)
    chunks = []
    step = CHUNK_SIZE - OVERLAP

    for section in split_sections(label_words(pages, domain)):
        for start in range(0, len(section), step):
            piece = section[start : start + CHUNK_SIZE]
            first = piece[0]
            text = " ".join(w["word"] for w in piece)
            codes = find_codes(text, domain)
            chunks.append({
                "text": text,
                "metadata": {
                    "source": source,
                    "page_number": first["page"],
                    "heading": first["heading"],
                    "subheading": first["subheading"],
                    "chunk_index": len(chunks),
                    "domain": domain,
                    "rule_number": first["rule_number"],
                    "sub_rule": first["sub_rule"],
                    "codes": codes,
                    "code_types": sorted({code.split()[0] for code in codes}),
                },
            })
            if start + CHUNK_SIZE >= len(section):
                break

    return chunks
