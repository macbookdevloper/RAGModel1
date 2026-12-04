import re
import textwrap


def clean_text(text):
    """Remove PDF/markdown noise (HTML tags, bold markers, table lines, headings) to get readable text."""
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"</?u>|</?sup>", "", text)
    text = text.replace("**", "")
    text = re.sub(r"\|?-{3,}\|?", "", text)
    text = re.sub(r"\s*\|\s*", " | ", text)
    text = re.sub(r"#{1,6}\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def print_chunks(chunks, max_chars=600, width=100):
    """Print each chunk as a clean, readable block.

    max_chars: how much text to show per chunk (None shows all of it).
    width: line wrap width.
    """
    print(f"\n{'=' * width}")
    print(f" RETRIEVED CHUNKS: {len(chunks)}".center(width))
    print(f"{'=' * width}\n")

    for i, chunk in enumerate(chunks, 1):
        score = chunk.get("score")
        score = f"{score:.4f}" if isinstance(score, (int, float)) else "-"
        source = chunk.get("source") or "N/A"
        page = chunk.get("page_number") if chunk.get("page_number") is not None else "N/A"
        heading = chunk.get("heading") or "-"
        subheading = chunk.get("subheading") or ""

        print(f"[{i}] Score: {score}  |  {source}  |  Page {page}")
        print(f"    Heading   : {heading}")
        if subheading:
            print(f"    Subheading: {subheading}")
        print("    " + "-" * (width - 4))

        text = clean_text(chunk.get("text") or "")
        if max_chars and len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " ..."

        for line in textwrap.wrap(text, width=width - 4):
            print(f"    {line}")

        print(f"\n{'-' * width}\n")
