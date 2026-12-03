import os
from datetime import datetime, timezone
from functools import lru_cache

from dotenv import load_dotenv
from bson import ObjectId
from pymongo import MongoClient, ReturnDocument

load_dotenv()

@lru_cache(maxsize=1)
def get_db():
    client = MongoClient(os.environ["MONGO_URL"])
    db = client[os.environ["MONGO_DB"]]
    db.books.create_index("name", unique=True)
    db.chunks.create_index([("book_id", 1), ("chunk_index", 1)])
    db.conversations.create_index([("user_id", 1), ("created_at", -1)])
    db.messages.create_index([("conversation_id", 1), ("created_at", 1)])
    return db


def save_book(name, total_pages):
    now = datetime.now(timezone.utc)
    book = get_db().books.find_one_and_update(
        {"name": name},
        {"$set": {"total_pages": total_pages, "updated_at": now}, "$setOnInsert": {"created_at": now}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return book["_id"]


def save_chunks(book_id, chunks):
    db = get_db()
    db.chunks.delete_many({"book_id": book_id})
    docs = [
        {"book_id": book_id, "chunk_index": i, "text": chunk["text"], "metadata": chunk["metadata"]}
        for i, chunk in enumerate(chunks)
    ]
    if docs:
        db.chunks.insert_many(docs)
    db.books.update_one({"_id": book_id}, {"$set": {"total_chunks": len(docs)}})
    return len(docs)


def list_books(names=None):
    query = {"name": {"$in": names}} if names else {}
    return list(get_db().books.find(query).sort("name", 1))


def load_chunks(book_id):
    return list(get_db().chunks.find({"book_id": book_id}).sort("chunk_index", 1))


def create_conversation(user_id):
    now = datetime.now(timezone.utc)
    result = get_db().conversations.insert_one({"user_id": user_id, "created_at": now, "updated_at": now})
    return result.inserted_id


def get_conversation(conversation_id, user_id=None):
    if not ObjectId.is_valid(conversation_id):
        return None
    query = {"_id": ObjectId(conversation_id)}
    if user_id is not None:
        query["user_id"] = user_id
    return get_db().conversations.find_one(query)


def get_latest_conversation(user_id):
    return get_db().conversations.find_one({"user_id": user_id}, sort=[("updated_at", -1)])


def get_or_create_conversation(user_id, conversation_id=None):
    # 1. By conversation_id  2. else the user's most recent conversation  3. else a new one.
    conversation = get_conversation(conversation_id, user_id) if conversation_id else None
    if not conversation:
        conversation = get_latest_conversation(user_id)
    return conversation["_id"] if conversation else create_conversation(user_id)


def list_conversations(user_id):
    return list(get_db().conversations.find({"user_id": user_id}).sort("created_at", -1))


def save_summary(conversation_id, summary, summarized_count):
    get_db().conversations.update_one(
        {"_id": conversation_id},
        {"$set": {"summary": summary, "summarized_count": summarized_count}},
    )


def add_message(conversation_id, role, content, sources=None):
    now = datetime.now(timezone.utc)
    db = get_db()
    message = {"conversation_id": conversation_id, "role": role, "content": content, "created_at": now}
    if sources is not None:
        message["sources"] = sources
    result = db.messages.insert_one(message)
    db.conversations.update_one({"_id": conversation_id}, {"$set": {"updated_at": now}})
    return result.inserted_id


def save_rewritten_question(message_id, rewritten_question):
    get_db().messages.update_one({"_id": message_id}, {"$set": {"rewritten_question": rewritten_question}})


def get_messages(conversation_id):
    return list(get_db().messages.find({"conversation_id": ObjectId(conversation_id)}).sort("created_at", 1))


def delete_conversation(conversation_id, user_id):
    conversation = get_conversation(conversation_id, user_id)
    if not conversation:
        return False
    db = get_db()
    db.messages.delete_many({"conversation_id": conversation["_id"]})
    db.conversations.delete_one({"_id": conversation["_id"]})
    return True
