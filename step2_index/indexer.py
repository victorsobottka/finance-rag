# indexer.py — keep each company's latest annual report in the vector store
from langchain_community.document_loaders import TextLoader

from step1_fetch.edgar_fetcher import fetch_and_save, get_latest_annual_filing
from step2_index.ingest import chunk_documents


def ensure_ticker_indexed(vectorstore, ticker: str) -> None:
    """
    Ensure a company's LATEST annual report is indexed.
    Auto-refreshes if SEC has a newer filing than what we have cached.
    """
    ticker = ticker.upper()
    filing = get_latest_annual_filing(ticker)

    # Check what we already have indexed
    existing = vectorstore.get(where={"ticker": ticker}, limit=1)
    if existing["ids"]:
        indexed_date = existing["metadatas"][0].get("filing_date")
        if indexed_date == filing["date"]:
            print(f"{ticker} already indexed with latest filing ({filing['date']})")
            return
        print(f"{ticker} filing outdated ({indexed_date} -> {filing['date']}), refreshing...")

    print(f"Fetching {ticker} {filing['form']} from SEC EDGAR...")
    path = fetch_and_save(ticker, filing)

    docs = TextLoader(path, encoding="utf-8").load()
    for doc in docs:
        doc.metadata.update(
            source=ticker, ticker=ticker, doc_type=filing["form"], filing_date=filing["date"]
        )
    chunks = chunk_documents(docs)

    # Remove the old filing only now that the new one has been downloaded
    if existing["ids"]:
        vectorstore.delete(where={"ticker": ticker})

    for start in range(0, len(chunks), 1000):  # Chroma limits the size of one insert
        vectorstore.add_documents(chunks[start:start + 1000])
    print(f"{ticker} indexed — {len(chunks)} chunks ({filing['date']})")
