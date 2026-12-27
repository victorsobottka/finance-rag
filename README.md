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

Ask questions about the latest annual report of companies listed in the US: a 10-K, or a 20-F for foreign companies such as Sanofi. Data is pulled **live from SEC EDGAR** — no static files. Just type a company name and ask.

**Live demo:** [huggingface.co/spaces/victorsobottka/finance-rag](https://huggingface.co/spaces/victorsobottka/finance-rag)

## How it works

1. You type a question mentioning a US-listed company ("What was Nvidia's revenue?")
2. The company is detected automatically and its latest 10-K or 20-F is fetched live from SEC EDGAR
3. The filing is parsed with table-aware extraction, chunked, and embedded into ChromaDB
4. Your question retrieves 12 chunks with hybrid search: keywords (BM25) and meaning (embeddings), merged by rank
5. A free model on OpenRouter answers using only the retrieved context, with source citations

Companies are indexed on demand and cached for the session — the first query for a new company takes a few seconds, subsequent queries are instant.

## Stack

- **LLM:** free models via OpenRouter (NVIDIA Nemotron first, with automatic fallback). Needs `OPENROUTER_API_KEY`
- **Embeddings:** HuggingFace all-MiniLM-L6-v2 (local, free)
- **Vector store:** ChromaDB
- **Retrieval:** hybrid BM25 + embeddings (1500-character chunks)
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
cp .env.example .env   # add your OPENROUTER_API_KEY
docker compose up --build
# API available at http://localhost:8000/docs
```

## Evaluation (RAGAS)

| Metric | Score | Target |
|--------|-------|--------|
| Faithfulness | 0.99 | > 0.70 |
| Context Precision | 0.64 | > 0.70 |

Evaluated on 5 AAPL questions (10-K filed 2026-11-03). The judge is NVIDIA Nemotron 3.5 Super, the same model that writes the answers. The needed text is now retrieved for all 5 questions, but it is not always ranked at the top, so Context Precision is still below target.

A separate search test, without an LLM, finds the needed text for 19 of 21 questions on the Apple and NVIDIA reports: `python step5_eval/eval_retrieval.py`

Run: `python step5_eval/eval_rag.py` (needs `OPENROUTER_API_KEY`)

## Project structure

The folders are numbered in the order of the process.

| Step | Where | What happens |
|------|-------|--------------|
| 0. Setup | `step0_setup/` | `environment.yml` creates the conda env. `build_company_index.py` builds `company_index.json`, the lookup of company names and tickers. Run once. |
| 1. Fetch | `step1_fetch/edgar_fetcher.py` | Finds the company in the question and downloads its latest 10-K or 20-F from SEC EDGAR |
| 2. Index | `step2_index/` | `indexer.py` keeps each company's latest filing indexed, `ingest.py` splits it into chunks, `vectorstore.py` opens the ChromaDB store |
| 3. Answer | `step3_rag/rag_chain.py` | Retrieves the relevant chunks (hybrid search), fills the finance prompt and calls the LLM |
| 4. App | `step4_app/` | `gradio_app.py` is the chat UI and runs steps 1 to 3 for each question. `api.py` is the REST API, which does the same |
| 5. Evaluate | `step5_eval/` | `eval_retrieval.py` checks that the search finds the right text (free, no LLM). `eval_rag.py` gives RAGAS scores, saved to `eval_results.json` |

`app.py` in the root only starts the Gradio UI, because Hugging Face Spaces looks for it there. `data/` (downloaded filings) and `chroma_db/` (the index) are created when the app runs.

Run everything from the project root:

```bash
python step0_setup/build_company_index.py   # step 0, only to refresh the company list
python app.py                               # chat UI (steps 1-4)
uvicorn step4_app.api:app --port 8000       # REST API
python step5_eval/eval_retrieval.py         # step 5: search only
python step5_eval/eval_rag.py               # step 5: RAGAS
```
