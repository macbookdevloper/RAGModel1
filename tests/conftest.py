import hashlib
import os
import random
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ["MONGO_URL"] = os.getenv("TEST_MONGO_URL", "mongodb://127.0.0.1:27017")
os.environ["MONGO_DB"] = f"rag_test_{uuid.uuid4().hex[:8]}"
os.environ.update(QDRANT_URL="http://unused", COLBERT_URL="http://unused", VLLM_URL="http://unused/v1")

import pytest
import pytest_asyncio
from pymongo import MongoClient
from qdrant_client import QdrantClient

import embedder
import generator
import memory
import mongo_store
import prompt_templates
import vector_store

STOPWORDS = {"a", "an", "the", "is", "are", "of", "what", "about", "me", "tell", "how", "and",
             "its", "it", "this", "that", "to", "in", "for", "with", "does", "do", "please"}
DIM = 64


def words(text):
    return [w for w in re.findall(r"[a-z0-9$,]+", text.lower()) if w not in STOPWORDS] or ["empty"]


def word_vector(word):
    rng = random.Random(hashlib.sha256(word.encode()).digest())
    v = [rng.gauss(0, 1) for _ in range(DIM)]
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v]


def embed_text(text):
    vectors = [word_vector(w) for w in words(text)]
    dense = [sum(column) for column in zip(*vectors)]
    norm = sum(x * x for x in dense) ** 0.5
    indices = sorted({int(hashlib.md5(w.encode()).hexdigest(), 16) % 10_000 for w in words(text)})
    return {"dense": [x / norm for x in dense],
            "sparse": {"indices": indices, "values": [1.0] * len(indices)},
            "late": vectors}


async def fake_post_json(path, body):
    if path == "/query_embed":
        return embed_text(body["query"])
    items = [embed_text(t) for t in body["texts"]]
    return {key: [item[key] for item in items] for key in ("dense", "sparse", "late")}

FAKE_SUMMARY = (
    "The user is planning a team offsite in Lisbon for 12 people from 14 to 16 May. Maria handles "
    "the budget, capped at 9,000 euros including travel, and Tom books the venue. They chose the "
    "Alfama hotel over Belem because it is closer to the old town and has a meeting room for 15. "
    "Flights from Berlin cost about 210 euros per person. Dinner on the first night is at a seafood "
    "restaurant; the second night is still open. Open questions: a half-day sailing trip (quote "
    "pending, about 600 euros), who covers the airport transfer, and whether two colleagues from "
    "Madrid can join. Decision: no activities on the last day."
)


def prompt_kind(messages):
    system = messages[0]["content"]
    if system == prompt_templates.SUMMARY_PROMPT:
        return "summary"
    if system == prompt_templates.REWRITE_PROMPT:
        return "rewrite"
    return "answer"


def fake_reply(kind, messages):
    if kind == "summary":
        return FAKE_SUMMARY
    prompt = messages[-1]["content"]
    latest = prompt.split("User's latest message:\n")[1].split("\n")[0]
    product = re.search(r"Aurora X\d+", prompt)
    if product and re.search(r"\bits\b", latest):
        return f"What is the price of the {product.group(0)} laptop?"
    return latest


def make_fake_llm(calls):
    async def fake_chat(messages, temperature=0, max_tokens=None):
        kind = prompt_kind(messages)
        calls.append((kind, messages))
        return fake_reply(kind, messages)

    async def fake_chat_stream(messages, temperature=0):
        calls.append((prompt_kind(messages), messages))
        yield "The Aurora X200 laptop "
        yield "costs $1,299 [S1]."

    return fake_chat, fake_chat_stream


def count_calls(calls, kind):
    return sum(1 for k, _ in calls if k == kind)


def last_call(calls, kind):
    return [m for k, m in calls if k == kind][-1]

DOCUMENTS = [
    ("aurora.pdf", 3, "Aurora X200", "The price of the Aurora X200 laptop is $1,299 including VAT."),
    ("aurora.pdf", 4, "Battery", "The Aurora X200 laptop battery lasts 12 hours on a single charge."),
    ("policy.pdf", 1, "Returns", "Returns are accepted within 30 days of delivery with the receipt."),
]


@pytest.fixture(scope="session", autouse=True)
def mongo():
    client = MongoClient(os.environ["MONGO_URL"], serverSelectionTimeoutMS=2000)
    try:
        client.admin.command("ping")
    except Exception:
        pytest.skip(f"MongoDB not reachable at {os.environ['MONGO_URL']} (set TEST_MONGO_URL)")
    yield
    client.drop_database(os.environ["MONGO_DB"])


@pytest.fixture
def llm_calls(monkeypatch):
    calls = []
    fake_chat, fake_chat_stream = make_fake_llm(calls)
    monkeypatch.setattr(memory, "chat", fake_chat)
    monkeypatch.setattr(generator, "chat_stream", fake_chat_stream)
    return calls


@pytest_asyncio.fixture
async def services(monkeypatch):
    qdrant = QdrantClient(location=":memory:")
    monkeypatch.setattr(vector_store, "get_client", lambda: qdrant)
    monkeypatch.setattr(embedder, "post_json", fake_post_json)

    texts = [text for *_, text in DOCUMENTS]
    dense, sparse, late = await embedder.embed_docs(texts)
    chunks = [
        {"text": text, "metadata": {"source": source, "page_number": page, "heading": heading, "chunk_index": i},
         "embedding": d, "sparse_embedding": s, "colbert_embedding": c}
        for i, ((source, page, heading, text), d, s, c) in enumerate(zip(DOCUMENTS, dense, sparse, late))
    ]
    vector_store.ensure_collection(DIM, DIM)
    vector_store.upsert_chunks(chunks)
    return qdrant


@pytest.fixture
def user_id():
    return f"user-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def conversation_id(user_id):
    return str(mongo_store.create_conversation(user_id))
