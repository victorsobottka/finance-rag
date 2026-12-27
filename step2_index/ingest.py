# ingest.py — cleaned up version
# load_pdf() removed — edgar_fetcher.py handles all data loading now
# chunk_documents() is used by step2_index/indexer.py

from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(docs: list) -> list:
    """
    Split documents into chunks of up to 1500 characters with 300 of overlap,
    large enough to keep table rows together with their headings.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks from {len(docs)} pages")
    return chunks
