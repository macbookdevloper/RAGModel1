import os
import sys
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from generator import NO_ANSWER, ask_async
from generator import ask as answer_question
from generator import prepare, stream_answer, you_mean
from mongo_store import (
    add_message,
    create_conversation,
    delete_conversation,
    get_conversation,
    get_messages,
    get_or_create_conversation,
    list_conversations,
)

app = FastAPI(title="RAG API")

# Frontend dev server origins (comma-separated in CORS_ORIGINS to override).
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Conversation-Id"],
)


class AskRequest(BaseModel):
    question: str
    user_id: str
    conversation_id: str | None = None


class ChatRequest(BaseModel):
    user_id: str
    conversation_id: str
    message: str


class NewConversationRequest(BaseModel):
    user_id: str


def start_conversation(request):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id cannot be empty.")

    conversation_id = get_or_create_conversation(request.user_id, request.conversation_id)
    previous_messages = get_messages(conversation_id)
    message_id = add_message(conversation_id, "user", request.question)
    return conversation_id, previous_messages, message_id


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    conversation_id, previous_messages, message_id = start_conversation(request)

    try:
        result = answer_question(request.question, conversation_id, previous_messages, message_id)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")

    add_message(conversation_id, "assistant", result["answer"])
    return {"conversation_id": str(conversation_id), **result}

@app.post("/ask/stream")
async def ask_streaming(request: AskRequest):
    conversation_id, previous_messages, message_id = start_conversation(request)

    async def stream():
        search_question, chunks, history = await prepare(
            request.question, conversation_id, previous_messages, message_id
        )
        rewritten = you_mean(request.question, search_question)
        if rewritten:
            yield f"You mean: {rewritten}\n\n"

        pieces = []
        try:
            async for piece in stream_answer(search_question, chunks, history):
                pieces.append(piece)
                yield piece
        finally:
            if pieces:
                add_message(conversation_id, "assistant", "".join(pieces))

    return StreamingResponse(
        stream(),
        media_type="text/plain",
        headers={"X-Conversation-Id": str(conversation_id)},
    )


# --- Chat UI API (frontend: RAGFrontend/src/api/client.ts) -------------------
# Conversations and messages live in MongoDB (mongo_store.py); answers come from the
# same rewrite + ColBERT hybrid retrieval flow as /ask (generator.ask_async).

def to_epoch(dt):
    """MongoDB returns naive UTC datetimes; the frontend expects epoch seconds."""
    return dt.replace(tzinfo=timezone.utc).timestamp() if dt.tzinfo is None else dt.timestamp()


def to_source(number, chunk):
    return {
        "label": f"S{number}",
        "file": chunk.get("source"),
        "page": chunk.get("page_number"),
        "heading": chunk.get("heading"),
        "snippet": chunk["text"],
        "score": chunk.get("score"),
    }


def cited_sources(answer, chunks):
    """Chunks whose "<document> | <page>" is cited in the answer (all chunks if none match)."""
    if answer == NO_ANSWER:
        return []
    sources, seen = [], set()
    for chunk in chunks:
        key = (chunk.get("source"), chunk.get("page_number"))
        if key not in seen and f"{key[0]} | {key[1]}" in answer:
            seen.add(key)
            sources.append(chunk)
    return [to_source(i, c) for i, c in enumerate(sources or chunks, start=1)]


def find_conversation(conversation_id, user_id):
    conversation = get_conversation(conversation_id, user_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@app.post("/conversations")
def new_conversation(request: NewConversationRequest):
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id cannot be empty.")
    return {"conversation_id": str(create_conversation(request.user_id))}


@app.get("/conversations")
def user_conversations(user_id: str):
    """The user's conversations with messages, newest first: title = first question."""
    result = []
    for conversation in list_conversations(user_id):
        messages = get_messages(conversation["_id"])
        if not messages:
            continue
        first_question = next((m for m in messages if m["role"] == "user"), messages[0])
        result.append({
            "conversation_id": str(conversation["_id"]),
            "title": first_question["content"],
            "last_message": messages[-1]["content"],
            "updated_at": to_epoch(messages[-1]["created_at"]),
        })
    return sorted(result, key=lambda c: c["updated_at"], reverse=True)


@app.get("/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: str, user_id: str):
    conversation = find_conversation(conversation_id, user_id)
    return [
        {
            "message_id": str(m["_id"]),
            "role": m["role"],
            "content": m["content"],
            "sources": m.get("sources", []),
            "created_at": to_epoch(m["created_at"]),
        }
        for m in get_messages(conversation["_id"])
    ]


@app.delete("/conversations/{conversation_id}", status_code=204)
def remove_conversation(conversation_id: str, user_id: str):
    if not delete_conversation(conversation_id, user_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")


@app.post("/chat")
async def chat_message(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    conversation_id = find_conversation(request.conversation_id, request.user_id)["_id"]
    previous_messages = get_messages(conversation_id)
    message_id = add_message(conversation_id, "user", message)

    try:
        result = await ask_async(message, conversation_id, previous_messages, message_id)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")

    sources = cited_sources(result["answer"], result["sources"])
    answer_id = add_message(conversation_id, "assistant", result["answer"], sources)
    return {
        "answer": result["answer"],
        "sources": sources,
        "rewritten_question": result["question"],
        "message_id": str(answer_id),
    }
