import argparse
import asyncio

from embedder import embed_query
from vector_store import DEFAULT_COLLECTION, search


def retrieve(question, limit=20, min_score=None, collection=DEFAULT_COLLECTION):
    query_vector = asyncio.run(embed_query(question))
    hits = search(query_vector, limit, collection)
    chunks = []
    for hit in hits:
        if min_score is not None and hit.score < min_score:
            continue
        chunk = {
            "text": hit.payload["text"],
            "source": hit.payload.get("source"),
            "score": hit.score,
            # Some chunk files store "page_number", others "page_start".
            "page_number": hit.payload.get("page_number") or hit.payload.get("page_start"),
            "heading": hit.payload.get("heading"),
        }
        chunks.append(chunk)
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Search the stored chunks.")
    parser.add_argument("question")
    parser.add_argument("-k", "--limit", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args()

    chunks = retrieve(args.question, args.limit, args.min_score)

    if not chunks:
        print("No results.")
    for chunk in chunks:
        print(f"\nscore={chunk['score']:.3f}  page={chunk['page_number']}  heading={chunk['heading']!r}")
        print(chunk["text"][:300] + "...")


if __name__ == "__main__":
    main()
