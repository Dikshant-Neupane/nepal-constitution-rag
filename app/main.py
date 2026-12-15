from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.rag import answer, load_index

app = FastAPI(title="RAG for the Constitution of Nepal")
index = load_index()


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(index.chunks)}


@app.post("/ask")
def ask(q: Query):
    return answer(index, q.question, q.top_k)
