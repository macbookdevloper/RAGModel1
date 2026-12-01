import argparse
import sys
from pathlib import Path

# Lets us import our other folders (embeddings, vectordb) when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embeddings.embedder import Embedder
from vectordb.vector_store import DEFAULT_COLLECTION, VectorStore


class Retriever:
    """Finds the chunks of the book that are most similar to a question."""

    def __init__(self, collection=DEFAULT_COLLECTION):
        self.embedder = Embedder()  # turns text into a vector (list of numbers)
        self.store = VectorStore(collection)  # our Qdrant database

    def retrieve(self, question, limit=5, min_score=None):
        # Step 1: turn the question into a vector.
        query_vector = self.embedder.embed_query(question)

        # Step 2: ask Qdrant for the closest chunk vectors.
        hits = self.store.search(query_vector, limit)

        # Step 3: turn every hit into a simple dictionary.
        chunks = []
        for hit in hits:
            # Skip weak matches (low score = not similar to the question).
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
    # Command line usage:  python retriever.py "your question" -k 5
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
