from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.embeddings.embedding_model import load_embedding_model

CHROMA_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "medical_documents"


def create_vector_store(chunks):

    embeddings = load_embedding_model()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIRECTORY
    )

    print("Medical documents stored in ChromaDB.")

    return vector_store

def load_vector_store():

    embeddings = load_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIRECTORY
    )

    return vector_store


def get_all_stored_documents():
    """Retrieve all stored chunks from ChromaDB."""

    vector_store = load_vector_store()

    data = vector_store.get(
        include=["documents", "metadatas"]
    )

    documents = []

    for content, metadata in zip(
        data["documents"],
        data["metadatas"]
    ):
        documents.append(
            Document(
                page_content=content,
                metadata=metadata or {}
            )
        )

    return documents


def add_chunks_to_vector_store(chunks):
    """Add new chunks to existing ChromaDB using stable IDs."""

    if not chunks:
        print("No chunks received.")
        return None

    vector_store = load_vector_store()

    chunk_counters = {}
    chunk_ids = []

    for chunk in chunks:
        document_id = chunk.metadata.get("document_id")

        if not document_id:
            raise ValueError(
                "Every chunk must have a document_id."
            )

        chunk_counters[document_id] = (
            chunk_counters.get(document_id, 0) + 1
        )

        chunk_id = (
            f"{document_id}_chunk_"
            f"{chunk_counters[document_id]:04d}"
        )

        chunk.metadata["chunk_id"] = chunk_id
        chunk_ids.append(chunk_id)

    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    print(f"Successfully added {len(chunks)} chunks to ChromaDB.")

    return vector_store