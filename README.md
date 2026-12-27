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
5. A free model on OpenRouter answers using only the retrieved context, with source citations

Companies are indexed on demand and cached for the session — the first query for a new company takes a few seconds, subsequent queries are instant.

## Stack

- **LLM:** free models via OpenRouter (NVIDIA Nemotron first, with automatic fallback). Needs `OPENROUTER_API_KEY`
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
cp .env.example .env   # add your OPENROUTER_API_KEY
docker compose up --build
# API available at http://localhost:8000/docs
```

## Evaluation (RAGAS)

| Metric | Score | Target |
|--------|-------|--------|
| Faithfulness | 0.80 | > 0.70 |
| Context Precision | 0.90 | > 0.70 |

Evaluated on 5 AAPL questions. Run: `python step5_eval/eval_rag.py` (also needs `GROQ_API_KEY`, used by the judge model)

## Project structure

The folders are numbered in the order of the process.

| Step | Where | What happens |
|------|-------|--------------|
| 0. Setup | `step0_setup/` | `environment.yml` creates the conda env. `build_company_index.py` builds `company_index.json`, the lookup of company names and tickers. Run once. |
| 1. Fetch | `step1_fetch/edgar_fetcher.py` | Finds the company in the question and downloads its latest 10-K from SEC EDGAR |
| 2. Index | `step2_index/` | `ingest.py` splits the filing into chunks. `vectorstore.py` opens the ChromaDB store for the API and the evaluation (the Gradio app opens it itself) |
| 3. Answer | `step3_rag/rag_chain.py` | Retrieves the relevant chunks (MMR), fills the finance prompt and calls the LLM |
| 4. App | `step4_app/` | `gradio_app.py` is the chat UI and runs steps 1 to 3 for each question. `api.py` is the REST API, which runs step 3 on filings already indexed |
| 5. Evaluate | `step5_eval/eval_rag.py` | RAGAS quality scores, saved to `eval_results.json` |

`app.py` in the root only starts the Gradio UI, because Hugging Face Spaces looks for it there. `data/` (downloaded filings) and `chroma_db/` (the index) are created when the app runs.

Run everything from the project root:

```bash
python step0_setup/build_company_index.py   # step 0, only to refresh the company list
python app.py                               # chat UI (steps 1-4)
uvicorn step4_app.api:app --port 8000       # REST API
python step5_eval/eval_rag.py               # step 5
```
