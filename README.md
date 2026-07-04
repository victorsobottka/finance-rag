---
title: Finance RAG
emoji: 📊
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "6.10.0"
python_version: "3.11"
app_file: app.py
pinned: false
---

# Finance RAG — SEC Filing Q&A

![CI](https://github.com/victorsobottka/finance-rag/actions/workflows/ci.yml/badge.svg)

Ask questions about any US public company's latest 10-K filing. Data is pulled **live from SEC EDGAR** — no static files. Just type a company name and ask.

**Live demo:** [huggingface.co/spaces/victorsobottka/finance-rag](https://huggingface.co/spaces/victorsobottka/finance-rag)

## How it works

1. You type a question mentioning any US company ("What was Nvidia's revenue?")
2. The company is detected automatically and its latest 10-K is fetched live from SEC EDGAR
3. The filing is parsed with table-aware extraction, chunked, and embedded into ChromaDB
4. Your question retrieves the most relevant chunks using MMR (relevance + diversity)
5. Llama 3.1 answers using only the retrieved context, with source citations

Companies are indexed on demand and cached for the session — the first query for a new company takes a few seconds, subsequent queries are instant.

## Stack

- **LLM:** Llama 3.1 8B via Groq (free, sub-second inference)
- **Embeddings:** HuggingFace all-MiniLM-L6-v2 (local, free)
- **Vector store:** ChromaDB
- **Framework:** LangChain LCEL
- **Data source:** SEC EDGAR API (10,000+ US companies)
- **UI:** Gradio 6
- **API:** FastAPI REST endpoint
- **Observability:** Langfuse (cost + latency tracking)
- **Deployment:** Docker + Hugging Face Spaces
- **CI/CD:** GitHub Actions

## REST API

Query the RAG programmatically via FastAPI:

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What was gross margin?", "company": "AAPL"}'
```

Returns JSON with the answer, detected ticker, and response latency.

## Run with Docker

```bash
git clone https://github.com/victorsobottka/finance-rag.git
cd finance-rag
cp .env.example .env   # add your GROQ_API_KEY
docker compose up --build
# API available at http://localhost:8000/docs
```

## Evaluation (RAGAS)

| Metric | Score | Target |
|--------|-------|--------|
| Faithfulness | 0.80 | > 0.70 |
| Context Precision | 0.90 | > 0.70 |

Evaluated on 5 AAPL questions. Run: `python tests/eval_rag.py`

## Project structure

| File | Responsibility |
|------|---------------|
| `edgar_fetcher.py` | Fetches filings from SEC EDGAR, resolves company names to tickers, table-aware HTML parsing |
| `ingest.py` | Splits filings into finance-optimised chunks |
| `vectorstore.py` | Embeds chunks and manages ChromaDB |
| `rag_chain.py` | MMR retrieval + finance prompt + Groq LLM pipeline |
| `app.py` | Gradio UI + on-demand company indexing |
| `api.py` | FastAPI REST endpoint |
| `tests/eval_rag.py` | RAGAS quality evaluation |
