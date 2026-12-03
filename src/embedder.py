import asyncio
import json
from pathlib import Path

import httpx
from qdrant_client.models import SparseVector

from clients import get_embed_service_client
from outline_chunks import build_outline_chunks
from vector_store import DEFAULT_COLLECTION, ensure_collection, upsert_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATHS = [
    PROJECT_ROOT / "data/chunks/Artificial Intelligence, Machine Learning, and Deep Learning.chunks.json",
    PROJECT_ROOT / "data/chunks/mdcg_2021-24.chunks.json",
    PROJECT_ROOT / "data/chunks/md_mdcg_2019_14_mdr_codes.chunks.json",
    PROJECT_ROOT / "data/chunks/md_mdcg_2020_guidance_classification_ivd-md_en.chunks.json",
    PROJECT_ROOT / "data/chunks/md_mdcg_2021-14-guidance-ivdr-codes_en_0.chunks.json",
]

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


async def embed_and_store(chunks_path, collection, batch_size):
    chunks = json.loads(Path(chunks_path).expanduser().resolve().read_text(encoding="utf-8"))
    chunks += build_outline_chunks(chunks)

    texts = [chunk["text"] for chunk in chunks]
    vectors, sparse_vectors, colbert_vectors = await embed_docs(texts, batch_size)
    colbert_dim = len(colbert_vectors[0][0])
    print(f"Embedded {len(vectors)} chunks, dim={len(vectors[0])} (+ sparse, + ColBERT dim={colbert_dim})")

    chunks = [
        {**chunk, "embedding": vector, "sparse_embedding": sparse, "colbert_embedding": colbert}
        for chunk, vector, sparse, colbert in zip(chunks, vectors, sparse_vectors, colbert_vectors)
    ]

    ensure_collection(len(vectors[0]), colbert_dim, collection)
    count = upsert_chunks(chunks, collection)
    print(f"Stored {count} chunks in collection '{collection}'")


def main():
    for chunks_path in CHUNKS_PATHS:
        print("Embedding:", chunks_path)
        asyncio.run(embed_and_store(chunks_path, DEFAULT_COLLECTION, BATCH_SIZE))
        
if __name__ == "__main__":
    main()
