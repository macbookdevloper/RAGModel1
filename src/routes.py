import os
import sys
from asyncio import to_thread
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import config
from generator import ask_async, cited_sources, prepare, save_turn, stream_answer, you_mean
from mongo_store import (
    create_conversation,
    delete_conversation,
    get_conversation,
    get_messages,
    get_or_create_conversation,
    list_conversations,
)
from vector_store import delete_conversation_questions

app = FastAPI(title="RAG API")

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


async def start_conversation(request):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id cannot be empty.")
    conversation_id = await to_thread(get_or_create_conversation, request.user_id, request.conversation_id)
    return str(conversation_id)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask")
async def ask(request: AskRequest):
    conversation_id = await start_conversation(request)
    try:
        result = await ask_async(request.user_id, conversation_id, request.question.strip())
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")

    return {
        "conversation_id": conversation_id,
        "question": result["question"],
        "you_mean": result["you_mean"],
        "answer": result["answer"],
        "sources": result["chunks"],
    }


@app.post("/ask/stream")
async def ask_streaming(request: AskRequest):
    conversation_id = await start_conversation(request)
    question = request.question.strip()

    async def stream():
        context = await prepare(request.user_id, conversation_id, question)
        rewritten = you_mean(question, context["rewritten"])
        if rewritten:
            yield f"You mean: {rewritten}\n\n"

        pieces = []
        try:
            async for piece in stream_answer(context):
                pieces.append(piece)
                yield piece
        finally:
            if pieces:
                answer = "".join(pieces).strip()
                await save_turn(context, answer, cited_sources(answer, context["chunks"]))

    return StreamingResponse(
        stream(),
        media_type="text/plain",
        headers={"X-Conversation-Id": conversation_id},
    )


def to_epoch(dt):
    return dt.replace(tzinfo=timezone.utc).timestamp() if dt.tzinfo is None else dt.timestamp()


async def find_conversation(conversation_id, user_id):
    conversation = await to_thread(get_conversation, conversation_id, user_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@app.post("/conversations")
async def new_conversation(request: NewConversationRequest):
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id cannot be empty.")
    return {"conversation_id": str(await to_thread(create_conversation, request.user_id))}


def load_conversation_list(user_id):
    result = []
    for conversation in list_conversations(user_id):
        messages = get_messages(conversation["_id"], user_id)
        if not messages:
            continue
        first_question = next((m for m in messages if m["role"] == "user"), messages[0])
        result.append({
            "conversation_id": str(conversation["_id"]),
            "title": conversation.get("title") or first_question["content"],
            "last_message": messages[-1]["content"],
            "updated_at": to_epoch(messages[-1]["created_at"]),
        })
    return sorted(result, key=lambda c: c["updated_at"], reverse=True)


@app.get("/conversations")
async def user_conversations(user_id: str):
    return await to_thread(load_conversation_list, user_id)


@app.get("/conversations/{conversation_id}/messages")
async def conversation_messages(conversation_id: str, user_id: str):
    conversation = await find_conversation(conversation_id, user_id)
    messages = await to_thread(get_messages, conversation["_id"], user_id)
    return [
        {
            "message_id": str(m["_id"]),
            "role": m["role"],
            "content": m["content"],
            "sources": m.get("sources", []),
            "created_at": to_epoch(m["created_at"]),
        }
        for m in messages
    ]


@app.delete("/conversations/{conversation_id}", status_code=204)
async def remove_conversation(conversation_id: str, user_id: str):
    if not await to_thread(delete_conversation, conversation_id, user_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    await to_thread(delete_conversation_questions, config.QUESTIONS_COLLECTION, user_id, conversation_id)


@app.post("/chat")
async def chat_message(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    conversation = await find_conversation(request.conversation_id, request.user_id)

    try:
        result = await ask_async(request.user_id, str(conversation["_id"]), message)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "rewritten_question": result["question"],
        "message_id": result["message_id"],
    }
