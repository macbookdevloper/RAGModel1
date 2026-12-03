import asyncio
import sys

import httpx
from qdrant_client.models import SparseVector

from clients import get_embed_service_client
from mongo_store import list_books, load_chunks
from vector_store import DEFAULT_COLLECTION, delete_source, ensure_collection, upsert_chunks

BATCH_SIZE = 8
MAX_PARALLEL_BATCHES = 4
TIMEOUT = 300


def to_sparse(item):
    return SparseVector(indices=item["indices"], values=item["values"])

async def post_json(path, body):
    client = get_embed_service_client(TIMEOUT)
    response = await client.post(path, cast_to=httpx.Response, body=body)
    return response.json()


async def embed_batch(texts, limiter):
    async with limiter:
        data = await post_json("/embed", {"texts": texts})
    return data["dense"], [to_sparse(s) for s in data["sparse"]], data["late"]


async def embed_docs(texts, batch_size=BATCH_SIZE):
    limiter = asyncio.Semaphore(MAX_PARALLEL_BATCHES)
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    results = await asyncio.gather(*[embed_batch(b, limiter) for b in batches])
    dense = [v for d, _, _ in results for v in d]
    sparse = [v for _, s, _ in results for v in s]
    late = [v for _, _, l in results for v in l]
    return dense, sparse, late


async def embed_question(question):
    data = await post_json("/query_embed", {"query": question})
    return data["dense"], to_sparse(data["sparse"]), data["late"]


async def embed_and_store(book, collection, batch_size):
    book_id = str(book["_id"])
    chunks = [
        {"id": str(doc["_id"]), "text": doc["text"], "metadata": dict(doc["metadata"])}
        for doc in load_chunks(book["_id"])
    ]
    if not chunks:
        print("No chunks in MongoDB for", book["name"])
        return

    for chunk in chunks:
        chunk["metadata"]["book_id"] = book_id

    texts = [chunk["text"] for chunk in chunks]
    vectors, sparse_vectors, colbert_vectors = await embed_docs(texts, batch_size)
    colbert_dim = len(colbert_vectors[0][0])
    print(f"Embedded {len(vectors)} chunks, dim={len(vectors[0])} (+ sparse, + ColBERT dim={colbert_dim})")

    chunks = [
        {**chunk, "embedding": vector, "sparse_embedding": sparse, "colbert_embedding": colbert}
        for chunk, vector, sparse, colbert in zip(chunks, vectors, sparse_vectors, colbert_vectors)
    ]

    ensure_collection(len(vectors[0]), colbert_dim, collection)
    delete_source(book["name"], collection)
    count = upsert_chunks(chunks, collection)
    print(f"Stored {count} chunks in collection '{collection}'")


def main():
    books = list_books(sys.argv[1:] or None)
    if not books:
        print("No books in MongoDB. Run: python src/ingest.py")
    for book in books:
        print("Embedding:", book["name"])
        asyncio.run(embed_and_store(book, DEFAULT_COLLECTION, BATCH_SIZE))


if __name__ == "__main__":
    main()
