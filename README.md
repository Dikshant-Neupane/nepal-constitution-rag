# RAG for the Constitution of Nepal

A retrieval-augmented question answering system over the Constitution of Nepal
(English text published by the Nepal Law Commission). It answers questions
from the document text, cites the article each answer came from, and deflects
questions the document does not cover instead of guessing.

This README states only what was built and measured. Numbers below come from
runs of the code in this repository.

![Front page](docs/front-page.png)

## What was built

- Corpus: the Constitution of Nepal English text, extracted to
  `data/constitution.txt` (about 55,000 words), split into 457 chunks.
- Chunking splits on numbered article headings and caps chunks at 220 words,
  so a citation points at a specific article.
- Retrieval is hybrid, in three stages:
  1. BM25 keyword search for exact terms.
  2. Dense embeddings (bge-small-en-v1.5, run locally through fastembed,
     384 dimensions per chunk) for meaning.
  3. Reciprocal rank fusion of the two rankings, then a cross-encoder
     reranker (ms-marco-MiniLM-L-6-v2, local) over the top 20 candidates.
- Explicit article questions ("What does Article 17 say?") are pinned to that
  article ahead of reranking.
- Answers are extractive: the system returns the retrieved article text with
  chunk citations. There is no LLM generation in this version.
- Out-of-scope questions are deflected with a fixed response that states what
  was searched, what the system covers, and suggests in-scope questions. The
  API returns `reason: "out_of_scope"` and a `suggestions` list.
- FastAPI service with a front page at `/`, `GET /health`, and `POST /ask`
  with input validation. The front page is a single static HTML file with an
  editorial layout and a draggable article-card strip.
- Dockerfile, and GitHub Actions CI running the tests and the evaluation.
- Four unit tests, including a regression test for article questions.

First run downloads two local models (embedding and reranker, roughly
200 MB total) and caches the chunk vectors on disk. No API key is used.
If fastembed is not installed, retrieval falls back to BM25 only and answer
quality drops; that fallback exists so tests and CI stay light.

## How questions are asked

Questions are plain English, sent to the front page or to `POST /ask`:

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What does Article 10 say about the right to citizenship?"}'
```

Question types that were tested, with examples:

- Article lookup: "What does Article 17 say about the right to freedom?"
- Named right or topic: "What constitutional rights are provided to women?"
- Institution or process: "How is the Prime Minister appointed?"
- Out of scope: "What is the price of petrol today?" (deflected)

## Measured results

Golden set in `evals/golden.json`: 30 answerable questions and 6
unanswerable questions, run through the real pipeline.

| Metric | Result |
|---|---|
| Hit@5 | 1.000 |
| MRR | 1.000 |
| Abstention on unanswerable | 5/6 |

Reproduce: `python3 evals/run_evals.py`

One unanswerable question (visa fees for tourists) is not deflected, because
the Constitution mentions citizenship and foreigners near the retrieved text.
That failure is kept visible rather than tuned away.

### Manual test with 35 unseen questions

On 2026-12-15 the system was tested with 35 questions that are not in the
golden set, covering basic provisions, fundamental rights, government
structure, advanced topics, and document-grounding questions. Result:

- 22 of 35 returned the correct article as the top answer. This includes all
  fundamental-rights questions (Articles 16, 17, 18, 20, 26, 27, 31, 38, 39),
  sovereignty (Article 2), official language (Article 7), citizenship
  (Article 10), state power division (Article 57), Prime Minister appointment
  (Article 76), amendment (Article 274), and President vacancy (Article 65).
- 13 of 35 returned a related but wrong article as the top answer. Examples:
  national symbols returned Article 265 instead of Article 9; emergency
  conditions returned a fragment instead of Article 273; House dissolution
  returned Article 280 instead of Article 85; Supreme Court and judicial
  independence returned transitional Article 300.
- 0 of 35 were refused. All 35 are covered by the document, so no refusal
  was correct behaviour.

Observed pattern from that test: specific questions, especially ones naming
an article or a right, are answered accurately. Broad survey questions
("What are the provisions regarding X?") are not reliable, because the answer
is spread across many articles and this version returns one chunk. Questions
asking to list all matching articles have the same limit.

## Known limits

- Answers are quoted article text, not written explanations.
- Broad and list-all questions return a single chunk and can pick a related
  but wrong article, as measured above.
- "How many provinces are there?" is deflected. The count is not stated as a
  number in the indexed text.
- One document only. No other laws or procedures are indexed.
- English text only. Nepali questions are not supported.
- First run needs internet access to download the two local models.

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `localhost:8000` for the front page.

Docker: `docker build -t nepal-rag . && docker run -p 8000:8000 nepal-rag`

Tests: `pytest tests -q`

Evaluation: `python3 evals/run_evals.py`

## Data source

Constitution of Nepal, English text, Nepal Law Commission
(www.lawcommission.gov.np), published in the Nepal Gazette 20 September 2015,
including first and second amendments. This project is an educational
retrieval system, not legal advice.
