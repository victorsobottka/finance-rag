from langchain_core.documents import Document

from step2_index.ingest import chunk_documents


def test_chunks_are_not_too_large():
    docs = [Document(page_content="word " * 900)]
    chunks = chunk_documents(docs)
    assert len(chunks) > 1, "Should split a long document"
    for chunk in chunks:
        assert len(chunk.page_content) <= 1500, "Chunk too large"

def test_no_empty_chunks():
    docs = [Document(page_content="Apple revenue was $89.5 billion.")]
    chunks = chunk_documents(docs)
    assert all(len(c.page_content.strip()) > 0 for c in chunks)

def test_metadata_preserved():
    docs = [Document(page_content="Revenue was $416 billion.", metadata={"ticker": "AAPL"})]
    chunks = chunk_documents(docs)
    assert all(c.metadata.get("ticker") == "AAPL" for c in chunks), "Metadata lost during chunking"
