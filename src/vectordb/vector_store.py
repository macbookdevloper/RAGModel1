from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

DEFAULT_EMBEDDINGS_PATH = (
    "data/embeddings/Artificial Intelligence, Machine Learning, and Deep Learning.embeddings.json"
)
DEFAULT_COLLECTION = "ai_ml_dl_book"


class VectorStore:
    def __init__(self, collection: str = DEFAULT_COLLECTION, url: str | None = None) -> None:
        # Connects to the Qdrant server from .env (QDRANT_URL).
        self.client = QdrantClient(url=url or os.environ["QDRANT_URL"])
        self.collection = collection

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection only if it does not exist (never deletes anything)."""
        if self.client.collection_exists(self.collection):
            return
        # A collection = a table of points. Each point = (id, vector, payload).
        # COSINE distance compares the *direction* of vectors, the usual choice for text.
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def upsert_chunks(self, chunks: list[dict[str, Any]], batch_size: int = 64) -> int:
        points = []
        for chunk in chunks:
            meta = chunk["metadata"]
            # Deterministic ID from source + chunk_index: re-running overwrites
            # the same points instead of creating duplicates.
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{meta['source']}#{meta['chunk_index']}"))
            points.append(
                PointStruct(
                    id=point_id,
                    vector=chunk["embedding"],
                    # payload = everything you want back with a search hit.
                    payload={"text": chunk["text"], **meta},
                )
            )

        for i in range(0, len(points), batch_size):
            self.client.upsert(collection_name=self.collection, points=points[i : i + batch_size])
            print(f"  stored {min(i + batch_size, len(points))}/{len(points)}", flush=True)
        return len(points)

    def search(self, query_vector: list[float], limit: int = 5) -> list[Any]:
        # Finds the `limit` nearest vectors to the query vector.
        return self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        ).points

def main() -> None:
    parser = argparse.ArgumentParser(description="Store embedded chunks in Qdrant.")
    parser.add_argument("embeddings_path", nargs="?", default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    args = parser.parse_args()

    chunks = json.loads(Path(args.embeddings_path).expanduser().resolve().read_text(encoding="utf-8"))
    store = VectorStore(args.collection)
    store.ensure_collection(len(chunks[0]["embedding"]))
    count = store.upsert_chunks(chunks)
    total = store.client.count(args.collection).count
    print(f"Stored {count} chunks in collection '{args.collection}' (total points: {total})")


if __name__ == "__main__":
    main()
