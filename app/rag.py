from __future__ import annotations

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


def stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


SYNONYMS = {
    "women": ["woman"], "woman": ["women"], "children": ["child"], "child": ["children"],
    "provinces": ["state", "province"], "province": ["state"],
    "amended": ["amendment"], "amend": ["amendment"],
    "appoints": ["appointed", "appointment"], "elected": ["election"],
    "protection": ["protect", "right"], "duties": ["duty"],
}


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
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_tokens = [tokens(c.text) for c in chunks]
        self.tf = [Counter(t) for t in self.doc_tokens]
        n = len(chunks)
        df = Counter()
        for t in self.doc_tokens:
            df.update(set(t))
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.avg_len = sum(len(t) for t in self.doc_tokens) / max(n, 1)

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

    def _tfidf(self, query: list[str]) -> dict[int, float]:
        q = Counter(query)
        qvec = {w: c * self.idf.get(w, 0) for w, c in q.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores: dict[int, float] = {}
        for i, tf in enumerate(self.tf):
            dot = sum(qvec[w] * tf.get(w, 0) * self.idf.get(w, 0) for w in qvec)
            if dot:
                dnorm = math.sqrt(sum((c * self.idf.get(w, 0)) ** 2 for w, c in tf.items())) or 1.0
                scores[i] = dot / (qnorm * dnorm)
        return scores

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        q = tokens(query)
        q = q + [stem(s) for w in list(q) for s in SYNONYMS.get(w, [])]
        if not q:
            return []
        fused: dict[int, float] = {}
        for scores in (self._bm25(q), self._tfidf(q)):
            ranked = sorted(scores, key=scores.get, reverse=True)[:30]
            for rank, idx in enumerate(ranked):
                fused[idx] = fused.get(idx, 0) + 1.0 / (60 + rank + 1)
        qset = set(q)
        for i, chunk in enumerate(self.chunks):
            heading = set(tokens(chunk.heading))
            overlap = len(qset & heading)
            if overlap:
                fused[i] = fused.get(i, 0) + 0.01 * overlap
        match = re.search(r"article\s+(\d{1,3})\b", query.lower())
        if match:
            prefix = f"{match.group(1)}."
            for i, chunk in enumerate(self.chunks):
                if chunk.text.startswith(prefix):
                    fused[i] = fused.get(i, 0) + 1.0
                    break
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [(self.chunks[i], fused[i]) for i in best]


def answer(index: HybridIndex, query: str, top_k: int = 5, min_score: float = 0.012) -> dict:
    hits = index.search(query, top_k)
    q = set(tokens(query))
    expanded = q | {stem(s) for w in q for s in SYNONYMS.get(w, [])}
    coverage = len(expanded & set(tokens(hits[0][0].text))) / len(q) if hits and q else 0.0
    if not hits or hits[0][1] < min_score or coverage < 0.34:
        return {"answer": "The indexed documents do not contain enough evidence to answer this.",
                "refused": True, "citations": [], "evidence": []}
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
    return HybridIndex(chunks)
