import argparse
import asyncio

from embedder import embed_question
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

PREVIEW_CHARS = 200


def print_chunks(question, chunks):
    print(f"\n===== Retrieved {len(chunks)} chunks for: {question!r}", flush=True)
    if not chunks:
        print("No results.", flush=True)
    for i, chunk in enumerate(chunks, 1):
        score = "-" if chunk["score"] is None else f"{chunk['score']:.4f}"
        preview = " ".join(chunk["text"].split())[:PREVIEW_CHARS]
        print(
            f"[{i}] score={score}  {chunk['source']}  page={chunk['page_number']}\n"
            f"    heading={chunk['heading']!r}  subheading={chunk['subheading']!r}\n"
            f"    {preview}...",
            flush=True,
        )
    print("=====\n", flush=True)


def retrieve(question, limit=20, min_score=None, collection=DEFAULT_COLLECTION):
    dense_vector, sparse_vector, colbert_vector = asyncio.run(embed_question(question))

    hits = hybrid_search(dense_vector, sparse_vector, colbert_vector, limit, collection)

    chunks = [
        to_chunk(hit, hit.score)
        for hit in hits
        if min_score is None or hit.score >= min_score
    ]
    print_chunks(question, chunks)
    return chunks


async def retrieve_async(question, limit=20, collection=DEFAULT_COLLECTION, query_filter=None):
    dense_vector, sparse_vector, colbert_vector = await embed_question(question)
    hits = await asyncio.to_thread(hybrid_search, dense_vector, sparse_vector, colbert_vector, limit,
                                   collection, query_filter)
    query_tokens = max(len(colbert_vector), 1)
    chunks = []
    for hit in hits:
        chunk = to_chunk(hit, hit.score / query_tokens)
        chunk["raw_score"] = hit.score
        chunks.append(chunk)
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Hybrid search over stored chunks.")
    parser.add_argument("question")
    parser.add_argument("-k", "--limit", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args()

    retrieve(args.question, args.limit, args.min_score)

if __name__ == "__main__":
    main()
