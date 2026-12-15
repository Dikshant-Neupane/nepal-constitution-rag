# RAG for the Constitution of Nepal

A retrieval-augmented question answering system over the Constitution of Nepal
(English text published by the Nepal Law Commission), built to prove production
RAG skills: hybrid retrieval, grounded answers with citations, abstention when
the documents do not contain the answer, and a measured evaluation harness.

## Measured results

Golden set: 30 answerable questions, 6 unanswerable, over 457 chunks.

| Metric | Result |
|---|---|
| Hit@5 | 1.000 |
| MRR | 1.000 |
| Abstention on unanswerable | 6/6 |

Reproduce: `python3 evals/run_evals.py`

Most golden questions share vocabulary with the source text, so these
numbers measure lexical retrieval, not paraphrase robustness. The one miss ("Who promulgated the constitution?") is kept in the golden set on
purpose. It shows where lexical retrieval fails and semantic embeddings or
query expansion would help, which is the next planned improvement.

## How it works

1. **Chunking** splits the document on numbered article headings and caps
   chunks at 220 words, so citations point at a specific article.
2. **Hybrid retrieval** fuses BM25 keyword search with dense embeddings (bge-small-en-v1.5, local) using
   reciprocal rank fusion. No model download or API key is required; the whole
   system runs on a laptop CPU.
3. **Grounded answering** returns the evidence text with chunk citations.
   If retrieval is weak or query-term coverage in the top chunk is low, the
   system abstains instead of guessing.
4. **Evaluation** runs a labelled golden set through the real pipeline and
   reports Hit@k, MRR and abstention rate.

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the official language of Nepal?"}'
```

Or with Docker: `docker build -t nepal-rag . && docker run -p 8000:8000 nepal-rag`

Tests: `pytest tests -q`

## Roadmap

- Sentence-transformer embeddings behind the same retrieval interface, with
  before/after eval numbers
- More documents: Citizenship Act, passport and driving licence procedures
- LLM generation constrained to cited evidence, with citation verification
- Deployed live demo

## Data source

Constitution of Nepal, English text, Nepal Law Commission
(www.lawcommission.gov.np), published in the Nepal Gazette 20 September 2015,
including first and second amendments. This project is an educational
retrieval system, not legal advice.
