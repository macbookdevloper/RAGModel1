import asyncio
import json
from pathlib import Path

from clients import get_embeddings_client, get_model
from vector_store import DEFAULT_COLLECTION, ensure_collection, upsert_chunks

# Add the chunks.json file of every PDF in this list.
CHUNKS_PATHS = [
    "data/chunks/Artificial Intelligence, Machine Learning, and Deep Learning.chunks.json",
    "data/chunks/mdcg_2021-24.chunks.json",
    "data/chunks/md_mdcg_2019_14_mdr_codes.chunks.json",
    "data/chunks/md_mdcg_2020_guidance_classification_ivd-md_en.chunks.json",
    "data/chunks/md_mdcg_2021-14-guidance-ivdr-codes_en_0.chunks.json",
]

BATCH_SIZE = 16
TIMEOUT = 120


async def embed_batch(client, model, texts):
    response = await client.embeddings.create(model=model, input=texts)
    data = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in data]


async def embed(texts, batch_size=BATCH_SIZE):
    client = get_embeddings_client(TIMEOUT)
    model = await get_model(client)
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    results = await asyncio.gather(*[embed_batch(client, model, b) for b in batches])
    return [vector for batch in results for vector in batch]


async def embed_query(text):
    vectors = await embed([text])
    return vectors[0]


async def embed_and_store(chunks_path, collection, batch_size):
    chunks = json.loads(Path(chunks_path).expanduser().resolve().read_text(encoding="utf-8"))

    vectors = await embed([chunk["text"] for chunk in chunks], batch_size)
    print(f"Embedded {len(vectors)} chunks, dim={len(vectors[0])}")

    chunks = [{**chunk, "embedding": vector} for chunk, vector in zip(chunks, vectors)]

    ensure_collection(len(vectors[0]), collection)
    count = upsert_chunks(chunks, collection)
    print(f"Stored {count} chunks in collection '{collection}'")


def main():
    # Embed and store every file in the list, one after another.
    for chunks_path in CHUNKS_PATHS:
        print("Embedding:", chunks_path)
        asyncio.run(embed_and_store(chunks_path, DEFAULT_COLLECTION, BATCH_SIZE))


if __name__ == "__main__":
    main()
