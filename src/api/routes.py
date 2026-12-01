import sys
from pathlib import Path

# Lets us import our other folders (generation, retrieval, ...).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from generation.generator import DEFAULT_MIN_SCORE, RAGPipeline

app = FastAPI(title="RAG API")

# Create the pipeline once when the server starts, then reuse it for every request.
pipeline = RAGPipeline()


# What the client must send to /ask.
class AskRequest(BaseModel):
    question: str
    limit: int = 5
    min_score: float = DEFAULT_MIN_SCORE


# GET /health -> quick check that the server is alive.
@app.get("/health")
def health():
    return {"status": "ok"}


# POST /ask -> answer a question using the book.
@app.post("/ask")
def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        return pipeline.ask(request.question, request.limit, request.min_score)
    except Exception as error:
        # Qdrant, the embeddings server or the LLM failed.
        raise HTTPException(status_code=502, detail=f"Upstream service error: {error}")
