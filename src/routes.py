import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from generator import ask as answer_question
from generator import prepare, stream_answer, you_mean
from mongo_store import add_message, get_messages, get_or_create_conversation

app = FastAPI(title="RAG API")


class AskRequest(BaseModel):
    question: str
    user_id: str
    conversation_id: str | None = None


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
