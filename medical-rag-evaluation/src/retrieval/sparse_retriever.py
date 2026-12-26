from langchain_classic.retrievers import BM25Retriever
from src.retrieval.vector_store import get_all_stored_documents


# Global BM25 retriever
_sparse_retriever = None


def create_sparse_retriever(chunks, k=3):
    """Create a BM25 retriever from document chunks."""

    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = k

    return retriever


def get_sparse_retriever(k=3):
    """Return existing BM25 retriever or create it once."""

    global _sparse_retriever

    if _sparse_retriever is None:
        chunks = get_all_stored_documents()

        if not chunks:
            raise ValueError("No documents found in ChromaDB.")

        _sparse_retriever = create_sparse_retriever(
            chunks,
            k=k
        )

        print("BM25 index created successfully.")

    _sparse_retriever.k = k

    return _sparse_retriever


def refresh_sparse_retriever(k=3):
    """Rebuild BM25 index after new documents are ingested."""

    global _sparse_retriever

    _sparse_retriever = None

    return get_sparse_retriever(k=k)