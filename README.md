# RAG for the Constitution of Nepal

An experimental question-answering system that retrieves passages from the
English text of the Constitution of Nepal. It returns an extract from the
highest-ranked passage with a chunk citation, or declines to answer when its
relevance checks fail. It does not generate an explanation.

Live demo: https://nepal-constitution-rag.vercel.app (first question on a
cold instance downloads the embedding models, so it can take a minute).

![Front page](docs/front-page.png)

The screenshot is illustrative; its displayed metrics are not a live
evaluation.

## How it works

- The included text is split at numbered headings into chunks of up to
  220 words. The current corpus produces 457 chunks.
- BM25 provides keyword search. When `fastembed` is installed, the system
  also uses local BAAI/bge-small-en-v1.5 embeddings and combines the rankings
  using reciprocal rank fusion. A local cross-encoder reranks up to 20
  candidates when it is available.
- Questions that name an article receive a ranking boost for its first chunk.
- The API returns the beginning of the top passage, chunk citations, and
  excerpts from retrieved passages. A heuristic may instead return an
  out-of-scope response with suggested questions.

The first run with the model dependencies may download models. Chunk
embeddings are cached under `data/.cache`. If `fastembed` or NumPy is not
installed, retrieval uses BM25 alone. The reranker is also optional if it
cannot be initialized. Results can differ between these modes.

## Evaluation

The included golden set has 30 answerable and 6 unanswerable questions.
On 2026-12-15, running the evaluation with BM25 alone (`fastembed` was not
installed) produced:

| Metric | Result |
|---|---:|
| Hit@5 | 0.967 |
| MRR | 0.950 |
| Abstention on unanswerable | 5/6 |

Hit@5 and MRR measure the rank of chunks containing the expected text for
the answerable questions; they do not measure whether the returned answer is
complete or correct. This small, fixed set is not a measure of general
reliability. Results may differ with the embedding and reranking models.

Reproduce the evaluation with `python evals/run_evals.py`. The command uses
the dependencies available in the active Python environment.

## Limitations

- Retrieval and abstention are heuristic: the system can return an irrelevant
  passage or decline a question that the document covers.
- The answer is a truncated extract from one chunk, not a complete article or
  a synthesized answer. Broad questions may need information from multiple
  passages.
- Citations identify retrieved chunks; they do not guarantee that a passage
  answers the question. Check the original text.
- Only the included English constitution text is indexed by default. It
  includes the first and second amendments; it may not reflect subsequent
  changes.
- This is an educational project, not legal advice.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://localhost:8000` or send a question to the API:

```bash
curl -X POST http://localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What does Article 10 say about the right to citizenship?"}'
```

The service also exposes `GET /health`. Run the tests with
`python -m pytest tests -q`.

With Docker:

```bash
docker build -t nepal-rag .
docker run -p 8000:8000 nepal-rag
```

## Data source

The included text identifies itself as the Constitution of Nepal, published
in the Nepal Gazette on 20 September 2015 and including the first and second
amendments. It carries the Nepal Law Commission's website address,
www.lawcommission.gov.np.
