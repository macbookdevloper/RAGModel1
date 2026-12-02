import argparse
import asyncio

from embedder import embed_query, embed_sparse_query
from vector_store import DEFAULT_COLLECTION, hybrid_search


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


def retrieve(question, limit=20, min_score=None, collection=DEFAULT_COLLECTION):
    dense_vector = asyncio.run(embed_query(question))
    sparse_vector = embed_sparse_query(question)

    hits = hybrid_search(dense_vector, sparse_vector, limit, collection)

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
