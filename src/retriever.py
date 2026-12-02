import argparse
import asyncio
import re

from qdrant_client.models import (
    FieldCondition,
    Filter,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
)

from embedder import embed_query, embed_sparse_query
from vector_store import DEFAULT_COLLECTION, hybrid_search

MENTIONS_RULE_RE = re.compile(r"\brules?\b", re.IGNORECASE)
QUERY_RULE_RE = re.compile(r"\brule\s+(\d{1,2})\b", re.IGNORECASE)


def format_page(payload):
    start = payload.get("page_number", payload.get("page_start"))
    end = payload.get("page_end")
    if start is not None and end is not None and end != start:
        return f"{start}–{end}"
    return start


def to_chunk(point, score=None):
    payload = point.payload
    return {
        "text": payload["text"],
        "source": payload.get("source"),
        "score": score,
        "page_number": format_page(payload),
        "heading": payload.get("heading"),
        "subheading": payload.get("subheading"),
    }


def rule_filter(question):
    # (Koi change nahi — bas unused `collection` param hata diya)
    if not MENTIONS_RULE_RE.search(question):
        return None
    rules = [f"Rule {int(n)}" for n in dict.fromkeys(QUERY_RULE_RE.findall(question))]
    return Filter(
        must_not=[
            IsEmptyCondition(is_empty=PayloadField(key="rule")),
            FieldCondition(key="rule", match=MatchValue(value="")),
        ],
        must=[FieldCondition(key="rule", match=MatchAny(any=rules))] if rules else None,
    )


def retrieve(question, limit=20, min_score=None, collection=DEFAULT_COLLECTION):
    # CHANGE 3: ab question ke DO vectors banenge
    dense_vector = asyncio.run(embed_query(question))   # meaning wala
    sparse_vector = embed_sparse_query(question)         # keyword wala (BM25)

    query_filter = rule_filter(question)

    # CHANGE 4: search -> hybrid_search (dono vectors pass karo)
    hits = hybrid_search(dense_vector, sparse_vector, limit, collection, query_filter)

    # Filter ke saath kuch na mile to bina filter ke dobara try karo (pehle jaisa)
    if query_filter and not hits:
        hits = hybrid_search(dense_vector, sparse_vector, limit, collection)

    # NOTE: RRF score cosine jaisa 0–1 nahi hota, ~0.01–0.03 range mein aata hai.
    # Isliye purana min_score (jaise 0.5) ab sab kuch filter kar dega — naya
    # threshold test karke set karo, ya None rakho.
    return [
        to_chunk(hit, hit.score)
        for hit in hits
        if min_score is None or hit.score >= min_score
    ]


def main():
    parser = argparse.ArgumentParser(description="Hybrid search over stored chunks.")
    parser.add_argument("question")
    parser.add_argument("-k", "--limit", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args()

    chunks = retrieve(args.question, args.limit, args.min_score)

    if not chunks:
        print("No results.")
    for chunk in chunks:
        score = "-" if chunk["score"] is None else f"{chunk['score']:.4f}"
        print(
            f"\nscore={score}  page={chunk['page_number']}  "
            f"heading={chunk['heading']!r}  subheading={chunk['subheading']!r}"
        )
        print(chunk["text"][:300] + "...")


if __name__ == "__main__":
    main()
