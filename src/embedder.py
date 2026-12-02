import asyncio
import json
from pathlib import Path

from functools import lru_cache
from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector

from clients import get_embeddings_client, get_model
from vector_store import DEFAULT_COLLECTION, ensure_collection, upsert_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATHS = [
    PROJECT_ROOT / "data/chunks/Artificial Intelligence, Machine Learning, and Deep Learning.chunks.json",
    PROJECT_ROOT / "data/chunks/mdcg_2021-24.chunks.json",
    PROJECT_ROOT / "data/chunks/md_mdcg_2019_14_mdr_codes.chunks.json",
    PROJECT_ROOT / "data/chunks/md_mdcg_2020_guidance_classification_ivd-md_en.chunks.json",
    PROJECT_ROOT / "data/chunks/md_mdcg_2021-14-guidance-ivdr-codes_en_0.chunks.json",
]

BATCH_SIZE = 16
MAX_PARALLEL_BATCHES = 4
TIMEOUT = 120


async def embed_batch(client, model, texts, limiter):
    async with limiter:
        response = await client.embeddings.create(model=model, input=texts)
    data = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in data]


async def embed(texts, batch_size=BATCH_SIZE):
    client = get_embeddings_client(TIMEOUT)
    model = await get_model(client)
    limiter = asyncio.Semaphore(MAX_PARALLEL_BATCHES)
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    results = await asyncio.gather(*[embed_batch(client, model, b, limiter) for b in batches])
    return [vector for batch in results for vector in batch]


async def embed_query(text):
    vectors = await embed([text])
    return vectors[0]


@lru_cache(maxsize=1)
def sparse_model():
    return SparseTextEmbedding("Qdrant/bm25")

def embed_sparse_query(text):
    emb = next(sparse_model().query_embed(text))
    return SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())


def embed_sparse_docs(texts):
    return [SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in sparse_model().embed(texts)]


async def embed_and_store(chunks_path, collection, batch_size):
    chunks = json.loads(Path(chunks_path).expanduser().resolve().read_text(encoding="utf-8"))

    texts = [chunk["text"] for chunk in chunks]
    vectors = await embed(texts, batch_size)
    sparse_vectors = embed_sparse_docs(texts)
    print(f"Embedded {len(vectors)} chunks, dim={len(vectors[0])} (+ BM25 sparse)")

    chunks = [
        {**chunk, "embedding": vector, "sparse_embedding": sparse}
        for chunk, vector, sparse in zip(chunks, vectors, sparse_vectors)
    ]

    ensure_collection(len(vectors[0]), collection)
    count = upsert_chunks(chunks, collection)
    print(f"Stored {count} chunks in collection '{collection}'")


def main():
    for chunks_path in CHUNKS_PATHS:
        print("Embedding:", chunks_path)
        asyncio.run(embed_and_store(chunks_path, DEFAULT_COLLECTION, BATCH_SIZE))
        
if __name__ == "__main__":
    main()
