from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.rag import answer, load_index

app = FastAPI(title="RAG for the Constitution of Nepal")
_index = None


def get_index():
    # Lazy: importing the app must not download embedding models, so the
    # home page and /health answer immediately on a cold instance.
    global _index
    if _index is None:
        _index = load_index()
    return _index


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "index_loaded": _index is not None,
            "chunks": len(_index.chunks) if _index else None}


@app.post("/ask")
def ask(q: Query):
    return answer(get_index(), q.question, q.top_k)
