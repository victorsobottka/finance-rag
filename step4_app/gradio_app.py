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
from step1_fetch.edgar_fetcher import extract_ticker_from_text
from step2_index.indexer import ensure_ticker_indexed
from step2_index.vectorstore import load_vectorstore
from step3_rag.rag_chain import build_rag_chain, build_retriever, get_langfuse_handler


# =============================================================================
# GLOBALS — loaded once on startup
# =============================================================================

vectorstore = load_vectorstore()


# =============================================================================
# PRE-LOAD AAPL on startup
# =============================================================================

print("Loading RAG system...")
ensure_ticker_indexed(vectorstore, "AAPL")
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
            ensure_ticker_indexed(vectorstore, ticker)
        except ValueError:
            return f"Could not find an annual report (10-K or 20-F) for '{ticker}'. Please check the ticker."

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
        "Ask questions about the latest annual report (10-K or 20-F) of any company listed in the US. "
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
