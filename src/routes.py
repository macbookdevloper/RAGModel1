import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import config
from generator import ask as answer_question
from generator import ask_stream
from chat_flow import handle_message
from vector_store import delete_conversation, list_user_conversations, load_chat_messages

app = FastAPI(title="RAG API")

# Frontend dev server origins (comma-separated in CORS_ORIGINS to override).
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str


class ChatRequest(BaseModel):
    user_id: str
    conversation_id: str
    message: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        return answer_question(request.question)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")

@app.post("/ask/stream")
async def ask_streaming(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    return StreamingResponse(ask_stream(request.question), media_type="text/plain")


@app.post("/chat")
async def chat_message(request: ChatRequest):
    """Memory + query rewriting + RAG answer (see chat_flow.py)."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        return await handle_message(request.user_id, request.conversation_id, request.message.strip())
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")


# --- Conversations (read/delete the chat memory saved by /chat) ----------------

@app.get("/conversations")
def list_conversations(user_id: str):
    """All conversations of a user, newest first."""
    try:
        return list_user_conversations(config.CHAT_COLLECTION, user_id)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Storage error: {error}")


@app.get("/conversations/{conversation_id}/messages")
def get_messages(conversation_id: str, user_id: str):
    """All messages of one conversation, oldest first."""
    try:
        messages = load_chat_messages(config.CHAT_COLLECTION, user_id, conversation_id)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Storage error: {error}")
    return [
        {
            "message_id": m["message_id"],
            "role": m["role"],
            "content": m["content"],
            "sources": m.get("sources") or [],
            "created_at": m["created_at"],
        }
        for m in messages
    ]


@app.delete("/conversations/{conversation_id}", status_code=204)
def remove_conversation(conversation_id: str, user_id: str):
    """Delete one conversation (messages + summary)."""
    try:
        delete_conversation(config.CHAT_COLLECTION, user_id, conversation_id)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Storage error: {error}")
