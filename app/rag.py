from __future__ import annotations

import hashlib
import os
import tempfile
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set(
    "the a an of to in and or is are be shall by for with as on at from that this it its "
    "what does do say says about which who whom when where why how can could article".split()
)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Serverless filesystems are read-only outside /tmp, so model downloads
# must cache there instead of fastembed's cwd-relative default.
MODEL_CACHE = os.environ.get(
    "FASTEMBED_CACHE_PATH", os.path.join(tempfile.gettempdir(), "fastembed_cache"))
os.environ.setdefault("HF_HOME", os.path.join(tempfile.gettempdir(), "hf_home"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "cache"))


def stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    return [stem(t) for t in TOKEN.findall(text.lower())
            if t not in STOP and (len(t) > 2 or t.isdigit())]


@dataclass
class Chunk:
    chunk_id: str
    source: str
    heading: str
    text: str


def chunk_document(text: str, source: str, max_words: int = 220) -> list[Chunk]:
    text = re.sub(r"www\.lawcommission\.gov\.np", "", text)
    parts = re.split(r"\n(?=\d{1,3}\.\s+[A-Z])", text)
    chunks: list[Chunk] = []
    for part in parts:
        clean = " ".join(part.split())
        if len(clean.split()) < 12:
            continue
        heading = clean[:90]
        words = clean.split()
        for i in range(0, len(words), max_words):
            piece = " ".join(words[i : i + max_words])
            if len(piece.split()) >= 12:
                chunks.append(Chunk(f"{source}:{len(chunks)}", source, heading, piece))
    return chunks


class HybridIndex:
    """BM25 for exact terms, dense embeddings for meaning, fused with RRF.

    Dense vectors come from a small local embedding model. If fastembed is
    not installed the index still works on BM25 + TF-IDF alone.
    """

    def __init__(self, chunks: list[Chunk], cache_dir: str | Path | None = None):
        self.chunks = chunks
        self.doc_tokens = [tokens(c.text) for c in chunks]
        self.tf = [Counter(t) for t in self.doc_tokens]
        n = len(chunks)
        df = Counter()
        for t in self.doc_tokens:
            df.update(set(t))
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.avg_len = sum(len(t) for t in self.doc_tokens) / max(n, 1)
        self._embedder = None
        self._reranker = None
        self.vectors = self._load_vectors(cache_dir)
        if self.vectors is not None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._reranker = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=MODEL_CACHE)
            except Exception:
                self._reranker = None

    def _load_vectors(self, cache_dir):
        try:
            import numpy as np
            from fastembed import TextEmbedding
        except ImportError:
            return None
        self._embedder = TextEmbedding(EMBED_MODEL, cache_dir=MODEL_CACHE)
        texts = [f"{c.heading}\n{c.text}" for c in self.chunks]
        digest = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"embeddings-{digest}.npy" if cache_dir else None
        if cache and cache.exists():
            vectors = np.load(cache)
            if len(vectors) == len(texts):
                return vectors
        vectors = np.array(list(self._embedder.embed(texts)), dtype="float32")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)
        return vectors

    def _bm25(self, query: list[str]) -> dict[int, float]:
        scores: dict[int, float] = {}
        k1, b = 1.5, 0.75
        for i, tf in enumerate(self.tf):
            dl = len(self.doc_tokens[i]) or 1
            s = 0.0
            for w in query:
                if w in tf:
                    s += self.idf.get(w, 0) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / self.avg_len))
            if s:
                scores[i] = s
        return scores

    def _dense(self, query: str) -> tuple[dict[int, float], float]:
        if self.vectors is None:
            return {}, 0.0
        import numpy as np

        q = np.array(list(self._embedder.embed([query]))[0], dtype="float32")
        q /= np.linalg.norm(q)
        sims = self.vectors @ q
        order = np.argsort(-sims)[:30]
        return {int(i): float(sims[i]) for i in order}, float(sims[order[0]])

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        q = tokens(query)
        if not q:
            return []
        dense, self.last_dense_top = self._dense(query)
        fused: dict[int, float] = {}
        for scores in (self._bm25(q), dense):
            ranked = sorted(scores, key=scores.get, reverse=True)[:30]
            for rank, idx in enumerate(ranked):
                fused[idx] = fused.get(idx, 0) + 1.0 / (60 + rank + 1)
        match = re.search(r"article\s+(\d{1,3})\b", query.lower())
        if match:
            prefix = f"{match.group(1)}."
            for i, chunk in enumerate(self.chunks):
                if chunk.text.startswith(prefix):
                    fused[i] = fused.get(i, 0) + 1.0
                    break
        candidates = sorted(fused, key=fused.get, reverse=True)[:20]
        self.last_rerank_top = None
        if match:
            self.last_rerank_top = 10.0
        elif self._reranker is not None and candidates:
            scores = list(self._reranker.rerank(
                query, [self.chunks[i].text for i in candidates]))
            order = sorted(range(len(candidates)), key=lambda j: -scores[j])
            self.last_rerank_top = float(scores[order[0]])
            candidates = [candidates[j] for j in order]
        return [(self.chunks[i], fused[i]) for i in candidates[:top_k]]


def answer(index: HybridIndex, query: str, top_k: int = 5) -> dict:
    hits = index.search(query, top_k)
    q = set(tokens(query))
    coverage = len(q & set(tokens(hits[0][0].text))) / len(q) if hits and q else 0.0
    dense_top = getattr(index, "last_dense_top", 0.0)
    rerank_top = getattr(index, "last_rerank_top", None)
    # Refuse when the reranker sees no relevant evidence, or when neither
    # meaning nor wording matches the corpus.
    if not hits or (rerank_top is not None and rerank_top < -4.0) or (
            rerank_top is None and coverage < 0.34 and dense_top < 0.72):
        return {
            "answer": (
                "That is outside what I can answer. I searched the Constitution "
                "of Nepal and found nothing in it that covers this question, so "
                "I will not guess. I can answer questions about fundamental "
                "rights, citizenship, the President, Parliament, the judiciary, "
                "and constitutional bodies. Try asking about one of those, or "
                "name an article, for example: What does Article 17 say?"
            ),
            "refused": True, "reason": "out_of_scope",
            "suggestions": [
                "What rights do citizens have?",
                "How is the President elected?",
                "What does Article 17 say?",
            ],
            "citations": [], "evidence": [],
        }
    citations = [{"chunk_id": c.chunk_id, "source": c.source, "heading": c.heading, "score": round(s, 4)}
                 for c, s in hits]
    lead = hits[0][0].text
    return {"answer": f"Based on the indexed text: {lead[:600]} [{hits[0][0].chunk_id}]",
            "refused": False, "citations": citations,
            "evidence": [c.text[:400] for c, _ in hits]}


def load_index(data_dir: str | Path = "data") -> HybridIndex:
    chunks: list[Chunk] = []
    for path in sorted(Path(data_dir).glob("*.txt")):
        chunks.extend(chunk_document(path.read_text(errors="ignore"), path.stem))
    if not chunks:
        raise FileNotFoundError(f"No .txt documents found in {data_dir}")
    return HybridIndex(chunks, cache_dir=Path(data_dir) / ".cache")
