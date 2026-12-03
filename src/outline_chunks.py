MIN_SUBHEADINGS = 3
OUTLINE_SUBHEADING = "Section outline"


def build_outline_chunks(chunks):
    groups = {}
    for chunk in chunks:
        meta = chunk["metadata"]
        source, heading = meta.get("source"), (meta.get("heading") or "").strip()
        if not source or not heading:
            continue

        first_page = meta.get("page_number")
        last_page = meta.get("page_end", first_page)
        group = groups.setdefault((source, heading), {"subheadings": {}, "pages": []})
        group["pages"] += [p for p in (first_page, last_page) if p is not None]

        subheading = (meta.get("subheading") or "").strip()
        if subheading and subheading not in group["subheadings"]:
            group["subheadings"][subheading] = first_page

    outlines = []
    for (source, heading), group in groups.items():
        subheadings = group["subheadings"]
        if len(subheadings) < MIN_SUBHEADINGS:
            continue

        lines = [f"Outline of section '{heading}' in {source}. "
                 f"This section contains {len(subheadings)} subsections:"]
        lines += [f"- {sub} (page {page})" for sub, page in subheadings.items()]

        pages = group["pages"]
        outlines.append({
            "id": f"outline:{heading}",
            "text": "\n".join(lines),
            "metadata": {
                "source": source,
                "heading": heading,
                "subheading": OUTLINE_SUBHEADING,
                "page_number": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "chunk_type": "outline",
            },
        })

    print(f"Created {len(outlines)} section outline chunks")
    return outlines
