from langchain_classic.retrievers import BM25Retriever
from src.retrieval.vector_store import get_all_stored_documents


# Store multiple BM25 retrievers
_sparse_retrievers = {}


def create_sparse_retriever(chunks, k=3):
    """Create a BM25 retriever from document chunks."""

    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = k

    return retriever


def get_sparse_retriever(k=3, source=None):
    """Return cached BM25 retriever or create one."""

    global _sparse_retrievers

    cache_key = source

    if cache_key not in _sparse_retrievers:

        chunks = get_all_stored_documents()

        # Filter documents by source
        if source:
            chunks = [
                chunk for chunk in chunks
                if chunk.metadata.get("source") == source
            ]

        if not chunks:
            raise ValueError(
                f"No documents found for source: {source}"
            )

        _sparse_retrievers[cache_key] = create_sparse_retriever(
            chunks,
            k=k
        )

        print(f"BM25 index created for source: {source}")

    retriever = _sparse_retrievers[cache_key]
    retriever.k = k

    return retriever


def refresh_sparse_retriever(k=3, source=None):
    """Rebuild BM25 index after ingestion."""

    global _sparse_retrievers

    _sparse_retrievers.pop(source, None)

    return get_sparse_retriever(k=k, source=source)