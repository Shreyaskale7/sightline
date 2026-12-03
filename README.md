# Sightline

Document question answering over SEC filings and your own PDFs. Every answer cites the exact page,
shows that page with the figures highlighted, or says **"I don't know"**.

| | |
|---|---|
| Retrieval Recall@5 | **0.752** (dense baseline 0.361) |
| Corpus | 15 semiconductor companies · 32 filings (10-K, 10-Q) · 2,353 pages |
| Benchmark | 54 hand-verified cases, 49 answerable |
| Answer correctness / abstention recall | 0.90 / 1.00 (see [caveat](#results)) |
| Models | BGE embedder and reranker on CPU, any OpenAI-compatible or Anthropic LLM |

**Contents:** [Why](#why) · [Capabilities](#capabilities) · [How it works](#how-it-works) ·
[Implementation](#implementation) · [Results](#results) · [Quickstart](#quickstart) ·
[API](#api) · [Deployment](#deployment) · [Limitations](#limitations)

## Why

A chat window can summarise one PDF. It struggles when the job is a library of filings and the
answer has to be checked: the documents outgrow the context window, cost scales with every page
sent, and a confident wrong figure looks the same as a right one.

Sightline retrieves a handful of pages from the whole corpus, answers only from those, verifies the
citations in code, and puts the source page next to the answer.

## Capabilities

| Mode | What it does |
|---|---|
| **Ask** | One question, a cited answer with highlighted page images, or an abstention |
| **Compare** | The same figure for up to 12 companies, each cell retrieved and cited separately |
| **Screen** | A yes/no criterion across companies, with the evidence for each match |
| **Diff** | What changed on a topic between a company's two latest filings of one form |
| **Watch** | Lists filings published at the SEC that the corpus has not ingested |
| **Upload** | Add your own PDFs (scanned pages are OCR'd) and query them the same way |

## How it works

```mermaid
flowchart LR
    subgraph ingest [Ingestion]
        E[SEC EDGAR HTML<br/>or uploaded PDF] --> PDF[PDF] --> T[Page text<br/>+ OCR fallback] --> I[(Chunk embeddings<br/>Qdrant + SQLite)]
    end
    Q[Question] --> R{Router}
    R --> F[Metadata filter<br/>+ decomposition] --> D[Dense top 20]
    I --> D
    D -->|comparison| K[Top 5 pages]
    D -->|otherwise| RR[Statement preference /<br/>cross-encoder + RRF] --> K
    K --> A[LLM answers from<br/>those pages only] --> V{Verifier}
    V -->|no valid citation| X[I don't know]
    V -->|cited| G[Numeric grounding<br/>+ highlight] --> O[Answer + page images]
```

## Implementation

### Ingestion (`ingest/`)
- **EDGAR client** with a mandatory `User-Agent` and a rate limiter under the SEC's 10 requests/second.
- **Rendering:** filing HTML becomes a PDF through headless Chromium; PyMuPDF extracts per-page text.
- **Page images on demand:** PNGs are rendered from the stored PDF when first viewed, which cut the
  deployable artifact from 794 MB to 56 MB.
- **Idempotent:** filings are keyed on accession number, uploads on a hash of their content.
- **OCR fallback** (RapidOCR) runs only on pages with no text layer.

### Retrieval (`retrieval/`, `agents/`)
- **Chunking:** overlapping windows of about 1,800 characters (200 overlap), collapsed back to pages,
  so the page stays the unit of retrieval and citation.
- **Dense search:** `BAAI/bge-small-en-v1.5` (384-d, ONNX) in embedded Qdrant.
- **Metadata filter:** company and form type are parsed from the question and applied before scoring.
- **Router:** a deterministic classifier (simple, comparison, multi-hop), with no LLM call.
- **Decomposition:** comparisons fan out per company and interleave results, and skip reranking so one
  company cannot crowd out another.
- **Statement preference:** for financial-figure questions, income-statement pages move to the top and
  the cross-encoder is skipped.
- **Reranking:** otherwise `BAAI/bge-reranker-base`, fused with the dense rank by Reciprocal Rank
  Fusion (k = 60).

### Answering and trust (`answerer.py`, `verify.py`, `grounding.py`, `highlight.py`)
- The model receives only the retrieved pages and tags each claim `[p:accession#page]`.
- The **verifier** is plain code: citations to pages that were never retrieved are dropped, and an
  answer with no valid citation becomes an abstention.
- **Numeric grounding** flags figures that are not on the cited page, and cited pages that disagree.
  It warns and does not rewrite.
- **Highlighting** draws boxes around the answer's figures on the page image.

### Operations
- Response cache, request throttle, retry with backoff, and model fallback when a free model is withdrawn.
- Versioned prompt registry, per-request trace returned in the API response, optional Langfuse.
- CI runs lint, tests and a retrieval-metric regression gate.
- Uploads can be archived to Google Cloud Storage with their vectors, so a restart restores them
  without re-embedding.

### A note on "visual"
The project began as visual-first retrieval over page images. A late-interaction model
(ColModernVBERT) was implemented and measured at **0.154** Recall@5 on CPU, and lowered the score when
fused with text. The shipped pipeline therefore **retrieves and answers from page text**; page images
are the evidence shown to the user. The visual retriever and an image-answering path remain in the
code for a GPU-class model.

## Results

54-case benchmark, 15 companies:

| Configuration | Recall@5 | nDCG@10 | MRR |
|---|--:|--:|--:|
| Dense, unfiltered | 0.361 | 0.283 | 0.220 |
| Routed (filter, chunking, decomposition, rerank) | 0.582 | 0.481 | 0.425 |
| + statement preference | 0.731 | 0.658 | 0.631 |
| **+ RRF of cross-encoder and dense rank** | **0.752** | **0.682** | **0.665** |

By question type: basic 0.786, multi-hop 0.778, **cross-company 0.375** (the weakest slice).

**Caveat on generation:** correctness 0.90 (26/29) and abstention recall 1.00 (5/5) were measured on
the earlier 44-case, 5-company set with routed retrieval at 0.603. They have not been re-run on the
current champion.

**Measured and rejected:**

| Idea | Outcome |
|---|---|
| BM25 and dense hybrid | Worse than dense alone (0.258 vs 0.313) |
| CPU visual retrieval | 0.154 alone, and hurt in fusion |
| Smaller chunks (900, 600) | First-stage recall fell |
| Larger embedder (`bge-base`) | First-stage recall fell in this pipeline (0.898 to 0.776) |

**Scanned uploads:** the OCR fallback took first-stage Recall@5 on image-only documents from 0.000 to
1.000 (2 questions, so a smoke check more than a benchmark).

**Cost:** reading 5 retrieved pages instead of every page is about 99.5% cheaper per query, modelled
at GPT-4o vision prices on a 1,345-page corpus.

Full history and reproduce commands: [`docs/RESULTS.md`](docs/RESULTS.md).

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,retrieval,ocr]"
pip install sentence-transformers                   # cross-encoder reranker (pulls torch)
playwright install chromium                         # renders EDGAR HTML to PDF
cp .env.example .env
```

In `.env`, set `SEC_USER_AGENT` to your name and email (the SEC requires it) and set `LLM_API_KEY`,
`LLM_BASE_URL` and `LLM_MODEL`. Optional: `LLM_FALLBACK_MODELS`, `UPLOADS_BUCKET`.

```bash
python scripts/ingest.py --tickers NVDA --tickers AMD --forms 10-K --limit 1
python scripts/index.py --chunked
uvicorn sightline.api.main:app
```

Open `http://localhost:8000` for the landing page, or `/app` for the console. Qdrant runs embedded,
so no database server is needed.

```bash
pytest -q                      # tests
ruff check src tests scripts   # lint
python -m sightline.eval.run   # evaluation (needs the ingested corpus)
```

The benchmark numbers need the full 32-filing corpus, which is not stored in the repository.

## API

| Endpoint | Purpose |
|---|---|
| `POST /query` | `{question, k, scope}` to answer, citations, trace, grounding warnings |
| `POST /compare` | `{question, tickers}` to one cited cell per company |
| `POST /screen` | `{criterion, tickers}` to matches with evidence |
| `POST /diff` | `{topic, ticker, form}` to changes between two filings |
| `POST /watch` | `{tickers}` to filings not yet ingested |
| `POST /upload` | Multipart PDF upload |
| `GET /pages/{accession}/{page_no}` | A cited page as PNG |
| `GET /stats`, `GET /health` | What the instance holds, and liveness |

Interactive docs are at `/docs`.

## Deployment

The `Dockerfile` bakes both models into the image and serves on port 7860 (or `$PORT`). The app has
been run on Google Cloud Run with a Cloud Storage bucket for uploads. See
[`docs/DEPLOY.md`](docs/DEPLOY.md) for what goes into the image.

## Project layout

```
src/sightline/
  ingest/      EDGAR client, rendering, OCR, SQLite store, uploads
  retrieval/   dense, chunking, filters, decomposition, rerank, routing, BM25, visual
  agents/      query router
  eval/        golden set, metrics, judge, calibration, regression gate
  api/         FastAPI app, landing page, console
  answerer.py  verify.py  grounding.py  highlight.py
  compare.py   diff.py    watch.py      uploads_archive.py
scripts/       ingestion and indexing CLIs
tests/         pytest suite
docs/          architecture, deployment, results
```

## Limitations

- **No authentication or per-user isolation.** Anyone with access to an instance can search its uploads.
- Queries are serialized because embedded Qdrant is single-client: suited to a demo, not heavy traffic.
- Cross-company retrieval is weak (0.375), and answer quality for Compare, Screen and Diff is unmeasured.
- Page images for uploads restored after a restart can fail to load.
- Free LLM tiers have daily request limits and withdraw models without notice.
- The LLM judge has not been calibrated against human labels (no Cohen's kappa yet).

## Design principle

Measure the baseline before adding anything clever. What does not earn its place is benched, and the
negative results are published alongside the wins.
