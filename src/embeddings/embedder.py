import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectordb.vector_store import DEFAULT_COLLECTION, VectorStore


load_dotenv()

DEFAULT_CHUNKS_PATH = (
    "data/chunks/Artificial Intelligence, Machine Learning, and Deep Learning.chunks.json"
)


class Embedder:
    def __init__(self, batch_size=16, timeout=120):
        self.base_url = os.environ["VLLM_EMBEDDINGS_URL"].rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    async def get_model(self, client):
        response = await client.get(f"{self.base_url}/models")
        response.raise_for_status()
        return response.json()["data"][0]["id"]

    async def embed_batch(self, client, model, texts):
        response = await client.post(
            f"{self.base_url}/embeddings",
            json={"model": model, "input": texts},
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]

    async def embed(self, texts):
        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            model = await self.get_model(client)
            results = await asyncio.gather(*[self.embed_batch(client, model, b) for b in batches])
        return [vector for batch in results for vector in batch]

    async def embed_query(self, text):
        vectors = await self.embed([text])
        return vectors[0]


async def embed_and_store(chunks_path, collection, batch_size):
    chunks = json.loads(Path(chunks_path).expanduser().resolve().read_text(encoding="utf-8"))


    embedder = Embedder(batch_size=batch_size)
    vectors = await embedder.embed([chunk["text"] for chunk in chunks])
    print(f"Embedded {len(vectors)} chunks, dim={len(vectors[0])}")

    chunks = [{**chunk, "embedding": vector} for chunk, vector in zip(chunks, vectors)]

    store = VectorStore(collection)
    store.ensure_collection(len(vectors[0]))
    count = store.upsert_chunks(chunks)
    print(f"Stored {count} chunks in collection '{collection}'")


def main():
    asyncio.run(embed_and_store(DEFAULT_CHUNKS_PATH, DEFAULT_COLLECTION, 16))


if __name__ == "__main__":
    main()
