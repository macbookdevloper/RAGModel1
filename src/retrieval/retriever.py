import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embeddings.embedder import Embedder
from vectordb.vector_store import DEFAULT_COLLECTION, VectorStore


class Retriever:

    def __init__(self, collection=DEFAULT_COLLECTION):
        self.embedder = Embedder()
        self.store = VectorStore(collection)

    def retrieve(self, question, limit=5, min_score=None):
        query_vector = asyncio.run(self.embedder.embed_query(question))
        hits = self.store.search(query_vector, limit)
        chunks = []
        for hit in hits:
            if min_score is not None and hit.score < min_score:
                continue
            chunk = {
                "text": hit.payload["text"],
                "score": hit.score,
                "page_number": hit.payload.get("page_number"),
                "heading": hit.payload.get("heading"),
            }
            chunks.append(chunk)
        return chunks


def main():
    parser = argparse.ArgumentParser(description="Search the stored chunks.")
    parser.add_argument("question")
    parser.add_argument("-k", "--limit", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args()

    retriever = Retriever()
    chunks = retriever.retrieve(args.question, args.limit, args.min_score)

    if not chunks:
        print("No results.")
    for chunk in chunks:
        print(f"\nscore={chunk['score']:.3f}  page={chunk['page_number']}  heading={chunk['heading']!r}")
        print(chunk["text"][:300] + "...")


if __name__ == "__main__":
    main()
