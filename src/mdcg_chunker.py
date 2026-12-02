import json
import re
from pathlib import Path

import pdfplumber

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data" / "mdcg_2021-24.pdf"
OUTPUT_DIR = PROJECT_ROOT / "data" / "chunks"
ALL_CHUNKS_FILE = "mdcg_chunks.json"
SEARCHABLE_CHUNKS_FILE = "mdcg_2021-24.chunks.json"

PDF_NAME_KEY = "mdcg_2021-24"
SOURCE_NAME = "mdcg_2021-24.pdf"
DOC_TITLE = "MDCG 2021-24"
RULES_SECTION = "4.2"
SECTION_FIRST_PAGE = 4
SECTION_LAST_PAGE = 16
RULES_FIRST_PAGE = 26
RULES_LAST_PAGE = 57
EXPECTED_RULE_COUNT = 22

PAGE_HEADER_BOTTOM = 80
PAGE_NUMBER_TOP = 552
FOOTNOTE_MAX_SIZE = 7
FOOTNOTE_MAX_X = 60
FOOTNOTE_MIN_TOP = 300
SUPERSCRIPT_MAX_SIZE = 8.5
HEADING_MIN_SIZE = 11.5
HEADING_WRAP_GAP = 18
PARAGRAPH_GAP = 16
TABLE_EDGE_MARGIN = 2
TABLE_COLUMNS = 3

BULLET_GLYPH = "\uf0b7"
BULLET = "•"
CATEGORY_NAMES = ["Non-invasive devices", "Invasive devices", "Active devices", "Special rules"]
NOT_A_CLASS = ["Note", "General"]
STRAY_LINES = ["-", "or"]

RULE_HEADING_RE = re.compile(r"^Rule\s+(\d+)\s*[-–—]?\s*(.*)$")
NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)*\s")


def keep_normal_chars(obj):
    if obj["object_type"] != "char":
        return True
    return obj["size"] >= SUPERSCRIPT_MAX_SIZE


def get_top(item):
    return item["top"]


def fix_bullets(text):
    return text.replace(BULLET_GLYPH, BULLET)


def join_cell_lines(text):
    text = fix_bullets(text or "")
    result = ""
    for line in text.split("\n"):
        line = line.strip()
        if line == "":
            continue
        if result == "":
            result = line
        elif line.startswith(BULLET):
            result = result + "\n" + line
        else:
            result = result + " " + line
    return result


def join_text_lines(lines):
    result = ""
    previous = None
    for line in lines:
        text = line["text"]
        if previous is None:
            result = text
        elif text.startswith(BULLET):
            result = result + "\n" + text
        elif previous["page"] != line["page"]:
            sentence_finished = previous["text"].endswith(".") or previous["text"].endswith(":")
            separator = "\n" if sentence_finished else " "
            result = result + separator + text
        elif line["top"] - previous["top"] > PARAGRAPH_GAP:
            result = result + "\n" + text
        else:
            result = result + " " + text
        previous = line
    return result


def find_footer_top(page):
    lines = page.extract_text_lines(return_chars=True)
    for line in lines:
        words = line["text"].split()
        first_char = line["chars"][0]
        is_tiny_number = first_char["size"] < FOOTNOTE_MAX_SIZE and words[0].isdigit()
        if is_tiny_number and line["x0"] < FOOTNOTE_MAX_X and line["top"] > FOOTNOTE_MIN_TOP:
            return line["top"]
    return PAGE_NUMBER_TOP


def line_is_inside_tables(line, tables):
    for table in tables:
        left, top, right, bottom = table.bbox
        overlaps_x = line["x1"] > left and line["x0"] < right
        inside_y = line["top"] >= top - TABLE_EDGE_MARGIN and line["bottom"] <= bottom + TABLE_EDGE_MARGIN
        if overlaps_x and inside_y:
            return True
    return False


def make_text_item(line, page_number):
    biggest = 0
    for char in line["chars"]:
        if char["size"] > biggest:
            biggest = char["size"]
    kind = "heading" if biggest >= HEADING_MIN_SIZE else "text"
    return {
        "kind": kind,
        "text": fix_bullets(line["text"]).strip(),
        "top": line["top"],
        "page": page_number,
    }


def make_row_items(table, footer_top, page_number):
    items = []
    extracted_rows = table.extract()
    for row_box, cells in zip(table.rows, extracted_rows):
        row_top = row_box.bbox[1]
        if row_top >= footer_top:
            continue
        cells = list(cells) + [None] * (TABLE_COLUMNS - len(cells))
        items.append({
            "kind": "row",
            "top": row_top,
            "page": page_number,
            "class": join_cell_lines(cells[0]),
            "rule_text": join_cell_lines(cells[1]),
            "examples": join_cell_lines(cells[2]),
        })
    return items


def looks_like_new_heading(text):
    if RULE_HEADING_RE.match(text) or NUMBERED_HEADING_RE.match(text):
        return True
    return text in CATEGORY_NAMES


def is_wrapped_heading_line(previous, item):
    if previous is None or previous["kind"] != "heading" or item["kind"] != "heading":
        return False
    if item["page"] != previous["page"]:
        return False
    if item["top"] - previous["top"] > HEADING_WRAP_GAP:
        return False
    return not looks_like_new_heading(item["text"])


def merge_wrapped_headings(items):
    merged = []
    for item in items:
        previous = None
        if merged:
            previous = merged[-1]
        if is_wrapped_heading_line(previous, item):
            previous["text"] = previous["text"] + " " + item["text"]
            previous["top"] = item["top"]
        else:
            merged.append(item)
    return merged


def read_page_items(page, page_number):
    footer_top = find_footer_top(page)
    clean_page = page.filter(keep_normal_chars)
    tables = clean_page.find_tables()

    items = []
    for line in clean_page.extract_text_lines(return_chars=True):
        if line["top"] < PAGE_HEADER_BOTTOM or line["top"] >= footer_top:
            continue
        if line_is_inside_tables(line, tables):
            continue
        item = make_text_item(line, page_number)
        if item["text"] in STRAY_LINES or item["text"] == "":
            continue
        items.append(item)
    for table in tables:
        items.extend(make_row_items(table, footer_top, page_number))

    items.sort(key=get_top)
    return merge_wrapped_headings(items)


def read_pages(pdf, first_page, last_page):
    all_items = []
    for page_number in range(first_page, last_page + 1):
        page = pdf.pages[page_number - 1]
        all_items.extend(read_page_items(page, page_number))
    return all_items


def row_to_text_item(item):
    text = ""
    for part in [item["class"], item["rule_text"], item["examples"]]:
        if part != "":
            text = text + " " + part
    text = text.strip()
    return {"kind": "text", "text": text, "top": item["top"], "page": item["page"]}


def make_section_path(heading, current_numbered):
    if NUMBERED_HEADING_RE.match(heading) or current_numbered == "":
        return heading
    return current_numbered + " > " + heading


def split_into_sections(items):
    sections = []
    current = None
    current_numbered = ""
    for item in items:
        if item["kind"] == "row":
            item = row_to_text_item(item)
        if item["kind"] == "heading":
            path = make_section_path(item["text"], current_numbered)
            if NUMBERED_HEADING_RE.match(item["text"]):
                current_numbered = item["text"]
            current = {"heading": item["text"], "section": path, "lines": [],
                       "page_start": item["page"], "page_end": item["page"]}
            sections.append(current)
        elif current is not None:
            current["lines"].append(item)
            current["page_end"] = item["page"]
    return sections


def build_section_chunks(items):
    chunks = []
    for section in split_into_sections(items):
        body = join_text_lines(section["lines"])
        if body == "":
            continue
        number = len(chunks) + 1
        chunk_id = f"mdcg-sec-{number:02d}"
        header = DOC_TITLE + " > " + section["section"]
        chunks.append({
            "id": chunk_id,
            "text": header + "\n" + body,
            "metadata": {
                "chunk_id": chunk_id,
                "source": SOURCE_NAME,
                "chunk_type": "section",
                "section": section["section"],
                "heading": section["section"],
                "page_start": section["page_start"],
                "page_end": section["page_end"],
            },
        })
    return chunks


def start_rule(number, title, category, page):
    return {"number": number, "title": title, "category": category, "mode": "explanation",
            "explanation": [], "practical": [], "rows": [], "page_start": page, "page_end": page}


def read_rule_title(item, expected_number):
    if item["kind"] != "heading":
        return None
    match = RULE_HEADING_RE.match(item["text"])
    if match is None:
        return None
    if int(match.group(1)) != expected_number:
        return None
    return match.group(2).strip()


def add_row_to_rule(rule, item):
    if item["class"] == "Class":
        return
    if item["class"] == "" and rule["rows"]:
        previous = rule["rows"][-1]
        previous["rule_text"] = append_cell(previous["rule_text"], item["rule_text"])
        previous["examples"] = append_cell(previous["examples"], item["examples"])
        previous["page_end"] = item["page"]
        return
    label = item["class"]
    if label == "!":
        label = "Note"
    elif label == "":
        label = "General"
    rule["rows"].append({"class": label, "rule_text": item["rule_text"], "examples": item["examples"],
                         "page_start": item["page"], "page_end": item["page"]})


def append_cell(old_text, new_text):
    if new_text == "":
        return old_text
    if old_text == "":
        return new_text
    if new_text.startswith(BULLET):
        return old_text + "\n" + new_text
    return old_text + " " + new_text


def add_text_to_rule(rule, item):
    text = item["text"]
    if text.startswith("General explanation of the rule"):
        rule["mode"] = "explanation"
    elif text.startswith("Practical issues of classification"):
        rule["mode"] = "practical"
    else:
        rule[rule["mode"]].append(item)


def split_into_rules(items):
    rules = []
    current = None
    category = ""
    for item in items:
        if item["kind"] == "heading" and item["text"] in CATEGORY_NAMES:
            category = item["text"]
            continue
        title = read_rule_title(item, len(rules) + 1)
        if title is not None:
            current = start_rule(len(rules) + 1, title, category, item["page"])
            rules.append(current)
            continue
        if current is None:
            continue
        current["page_end"] = item["page"]
        if item["kind"] == "row":
            add_row_to_rule(current, item)
        elif item["kind"] == "text":
            add_text_to_rule(current, item)
    return rules


def make_rule_id(rule_number):
    return f"mdcg-rule-{rule_number:02d}"


def make_rule_header(rule):
    return f"{DOC_TITLE} > {RULES_SECTION} > {rule['category']} > Rule {rule['number']}: {rule['title']}"


def format_row(row):
    if row["class"] == "Note":
        text = "Note: " + row["rule_text"]
    elif row["class"] == "General":
        text = "General statement: " + row["rule_text"]
    else:
        text = f"Class {row['class']}: {row['rule_text']}"
    if row["examples"] != "":
        text = text + "\n  Examples: " + row["examples"]
    return text


def list_classes(rule):
    classes = []
    for row in rule["rows"]:
        if row["class"] not in NOT_A_CLASS and row["class"] not in classes:
            classes.append(row["class"])
    return classes


def make_rule_metadata(rule, chunk_id, chunk_type):
    return {
        "chunk_id": chunk_id,
        "source": SOURCE_NAME,
        "chunk_type": chunk_type,
        "rule_no": rule["number"],
        "rule_title": rule["title"],
        "heading": f"Rule {rule['number']}: {rule['title']}",
        "category": rule["category"],
        "classes": list_classes(rule),
        "page_start": rule["page_start"],
        "page_end": rule["page_end"],
    }


def build_rule_chunk(rule):
    header = make_rule_header(rule)
    parts = [header]
    if rule["explanation"]:
        parts.append("General explanation of the rule:\n" + join_text_lines(rule["explanation"]))
    for row in rule["rows"]:
        parts.append(format_row(row))
    if rule["practical"]:
        parts.append("Practical issues of classification:\n" + join_text_lines(rule["practical"]))
    chunk_id = make_rule_id(rule["number"])
    return {"id": chunk_id, "text": "\n\n".join(parts),
            "metadata": make_rule_metadata(rule, chunk_id, "rule")}


def build_rule_class_chunks(rule):
    chunks = []
    parent_id = make_rule_id(rule["number"])
    for index, row in enumerate(rule["rows"], start=1):
        chunk_id = f"{parent_id}-c{index:02d}"
        metadata = make_rule_metadata(rule, chunk_id, "rule_class")
        metadata["parent_id"] = parent_id
        metadata["device_class"] = row["class"]
        metadata["page_start"] = row["page_start"]
        metadata["page_end"] = row["page_end"]
        text = make_rule_header(rule) + "\n" + format_row(row)
        chunks.append({"id": chunk_id, "text": text, "metadata": metadata})
    return chunks


def build_index_chunk(rules):
    lines = [f"{DOC_TITLE} > {RULES_SECTION} > Index of all {len(rules)} classification rules"]
    for rule in rules:
        classes = ", ".join(list_classes(rule))
        lines.append(f"Rule {rule['number']} ({rule['category']}): {rule['title']} [possible classes: {classes}]")
    return {"id": "mdcg-index", "text": "\n".join(lines), "metadata": {
        "chunk_id": "mdcg-index", "source": SOURCE_NAME, "chunk_type": "index",
        "section": "Index of rules", "heading": "Index of rules",
        "page_start": RULES_FIRST_PAGE, "page_end": RULES_LAST_PAGE}}


def chunk_mdcg_pdf(pdf_path):
    with pdfplumber.open(str(pdf_path)) as pdf:
        section_items = read_pages(pdf, SECTION_FIRST_PAGE, SECTION_LAST_PAGE)
        rule_items = read_pages(pdf, RULES_FIRST_PAGE, RULES_LAST_PAGE)

    chunks = build_section_chunks(section_items)
    rules = split_into_rules(rule_items)
    for rule in rules:
        chunks.append(build_rule_chunk(rule))
        chunks.extend(build_rule_class_chunks(rule))
    chunks.append(build_index_chunk(rules))
    return chunks


def chunk_pdf(path, default_chunker):
    if PDF_NAME_KEY in Path(path).name:
        return chunk_mdcg_pdf(path)
    return default_chunker(path)


def save_chunks(chunks):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_path = OUTPUT_DIR / ALL_CHUNKS_FILE
    all_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    searchable = []
    for chunk in chunks:
        if chunk["metadata"]["chunk_type"] != "rule":
            searchable.append(chunk)
    search_path = OUTPUT_DIR / SEARCHABLE_CHUNKS_FILE
    search_path.write_text(json.dumps(searchable, ensure_ascii=False, indent=2), encoding="utf-8")
    return all_path, search_path


def count_chunk_types(chunks):
    counts = {}
    for chunk in chunks:
        chunk_type = chunk["metadata"]["chunk_type"]
        counts[chunk_type] = counts.get(chunk_type, 0) + 1
    return counts


def fake_default_chunker(path):
    return "default chunker used for " + path


def self_test():
    chunks = chunk_mdcg_pdf(PDF_PATH)
    print("Chunks per type:", count_chunk_types(chunks))
    print("(expected: 22 sections, 22 rules, ~82 rule_class, 1 index)")

    rule_numbers = []
    for chunk in chunks:
        if chunk["metadata"]["chunk_type"] == "rule":
            rule_numbers.append(chunk["metadata"]["rule_no"])
    print("Rule numbers found:", rule_numbers)
    if rule_numbers != list(range(1, EXPECTED_RULE_COUNT + 1)):
        print("WARNING: rules are not exactly 1..22!")

    all_path, search_path = save_chunks(chunks)
    print("Saved:", all_path)
    print("Saved (vector DB only):", search_path)

    print("Router (other pdf):", chunk_pdf("other.pdf", fake_default_chunker))


if __name__ == "__main__":
    self_test()
