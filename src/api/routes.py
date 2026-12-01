import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from generation.generator import RAGPipeline

app = FastAPI(title="RAG API")
pipeline = RAGPipeline()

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
        return pipeline.ask(request.question)
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")
