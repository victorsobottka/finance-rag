# gradio_app.py — Gradio UI, started by app.py in the project root
# conda activate finance-rag

__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import traceback
import gradio as gr
from dotenv import load_dotenv
load_dotenv()

from openai import RateLimitError
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from step1_fetch.edgar_fetcher import fetch_and_save, extract_ticker_from_text, get_latest_filing_date
from step2_index.ingest import chunk_documents
from step3_rag.rag_chain import build_rag_chain, build_retriever, get_langfuse_handler


# =============================================================================
# GLOBALS — loaded once on startup
# =============================================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="finance_docs"
)


# =============================================================================
# CACHE + FRESHNESS — fetch, index, and auto-refresh stale filings
# =============================================================================

def ensure_ticker_indexed(ticker: str) -> None:
    """
    Ensure a ticker's LATEST 10-K is indexed in ChromaDB.
    Auto-refreshes if SEC has a newer filing than what we have cached.
    """
    ticker = ticker.upper()
    latest_date = get_latest_filing_date(ticker, form_type="10-K")

    # Check what we already have indexed
    existing = vectorstore.get(where={"ticker": ticker}, limit=1)

    if existing["ids"]:
        indexed_date = existing["metadatas"][0].get("filing_date")
        if indexed_date == latest_date:
            print(f"{ticker} already indexed with latest filing ({latest_date})")
            return
        # SEC has a newer filing — remove stale chunks before re-indexing
        print(f"{ticker} filing outdated ({indexed_date} -> {latest_date}), refreshing...")
        vectorstore.delete(where={"ticker": ticker})

    # Fetch and index the latest filing
    print(f"Fetching {ticker} 10-K from SEC EDGAR...")
    path = fetch_and_save(ticker, form_type="10-K")

    loader = TextLoader(path, encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = ticker
        doc.metadata["ticker"] = ticker
        doc.metadata["doc_type"] = "10-K"
        doc.metadata["filing_date"] = latest_date

    chunks = chunk_documents(docs)
    vectorstore.add_documents(chunks)
    print(f"{ticker} indexed — {len(chunks)} chunks ({latest_date})")


# =============================================================================
# PRE-LOAD AAPL on startup
# =============================================================================

print("Loading RAG system...")
ensure_ticker_indexed("AAPL")
print("Ready.")


# =============================================================================
# HISTORY HELPER
# =============================================================================

def get_content_string(msg) -> str:
    """Safely extract text content from a Gradio history message."""
    if isinstance(msg, dict):
        content = msg.get("content", "")
        if isinstance(content, list):
            return " ".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )
        return str(content)
    return str(msg)


# =============================================================================
# ANSWER FUNCTION
# =============================================================================

def answer(message: str, history: list) -> str:
    if not message.strip():
        return "Please ask a question about a company's financial filing."

    try:
        # Detect company from current message
        detected = extract_ticker_from_text(message)

        if detected:
            ticker = detected
        else:
            # Look back through history for the last detected ticker
            ticker = None
            for past_msg in reversed(history):
                content = get_content_string(past_msg)
                found = extract_ticker_from_text(content)
                if found:
                    ticker = found
                    break

        if not ticker:
            return (
                "I couldn't identify which company you're asking about. "
                "Please mention the company name or ticker — "
                "for example: 'What was Apple's gross margin?' or 'Tell me about NVDA.'"
            )

        # Ensure latest filing is indexed (auto-refreshes if stale)
        try:
            ensure_ticker_indexed(ticker)
        except ValueError:
            return f"Could not find SEC filings for '{ticker}'. Please check the ticker."

        retriever = build_retriever(vectorstore, ticker=ticker)
        chain = build_rag_chain(vectorstore, retriever=retriever)

        handler = get_langfuse_handler()
        config = {"callbacks": [handler]} if handler else {}
        response = chain.invoke(message, config=config)

        return f"[{ticker}] {response}"

    except RateLimitError:
        traceback.print_exc()
        return (
            "The free language models are busy or their limit has been reached. "
            "Please wait a minute and ask again."
        )
    except Exception as e:
        traceback.print_exc()
        return f"Error: {str(e)}"


# =============================================================================
# GRADIO UI
# =============================================================================

demo = gr.ChatInterface(
    fn=answer,
    title="Finance RAG — SEC Filing Q&A",
    description=(
        "Ask questions about any US public company's latest 10-K filing. "
        "Just mention the company name — no ticker needed. "
        "Data pulled live from SEC EDGAR and auto-refreshed when new filings appear."
    ),
    examples=[
        ["What was Apple's gross margin percentage?"],
        ["How did Nvidia's revenue grow last year?"],
        ["What are Microsoft's key risk factors?"],
        ["What is Google's cash position?"],
    ],
    # Caching would run every example at startup and use up the token limit
    cache_examples=False,
)
