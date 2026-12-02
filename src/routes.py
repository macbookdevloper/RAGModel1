import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from generator import ask as answer_question
from generator import ask_stream

app = FastAPI(title="RAG API")

class AskRequest(BaseModel):
    question: str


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
