__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')


import time
import traceback
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from step1_fetch.edgar_fetcher import extract_ticker_from_text
from step2_index.indexer import ensure_ticker_indexed
from step2_index.vectorstore import load_vectorstore
from step3_rag.rag_chain import build_rag_chain, build_retriever


app = FastAPI(
    title="Finance RAG API",
    description="Query the latest annual report (10-K or 20-F) of US-listed companies via SEC EDGAR",
    version="1.0"
)

# Load once on startup
vs = load_vectorstore()

class QueryRequest(BaseModel):
    question: str
    company: str = ""   # optional — detected from question if empty

class QueryResponse(BaseModel):
    answer: str
    ticker: str
    question: str
    latency_ms: int

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    start = time.time()

    # Resolve ticker
    ticker = extract_ticker_from_text(request.company or request.question)
    if not ticker:
        raise HTTPException(
            status_code=400,
            detail="Could not identify a company. Include company name or ticker."
        )

    try:
        ensure_ticker_indexed(vs, ticker)
        retriever = build_retriever(vs, ticker=ticker)
        chain = build_rag_chain(vs, retriever=retriever)
        answer = chain.invoke(request.question)
        latency = int((time.time() - start) * 1000)

        return QueryResponse(
            answer=answer,
            ticker=ticker,
            question=request.question,
            latency_ms=latency
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0"}

# Run from the project root: uvicorn step4_app.api:app --reload --port 8000
