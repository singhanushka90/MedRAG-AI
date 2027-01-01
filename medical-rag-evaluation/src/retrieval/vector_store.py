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
            Document(page_content=content,metadata=metadata or {}))
    return documents


def add_chunks_to_vector_store(chunks):
    """Add only missing chunks to ChromaDB using stable IDs."""

    if not chunks:
        print("No chunks received.")
        return 0

    vector_store = load_vector_store()

    documents_by_id = {}

    # Group chunks by document ID
    for chunk in chunks:
        document_id = chunk.metadata.get("document_id")

        if not document_id:
            raise ValueError(
                "Every chunk must have a document_id."
            )

        documents_by_id.setdefault(
            document_id, []
        ).append(chunk)

    chunks_to_add = []
    chunk_ids = []

    # Generate stable IDs for every chunk
    for document_id, document_chunks in documents_by_id.items():

        for index, chunk in enumerate(
            document_chunks, start=1
        ):
            chunk_id = f"{document_id}_chunk_{index:04d}"

            chunk.metadata["chunk_id"] = chunk_id

            chunks_to_add.append(chunk)
            chunk_ids.append(chunk_id)

    # Find which chunk IDs already exist
    existing = vector_store.get(
        ids=chunk_ids,
        include=["metadatas"]
    )

    existing_ids = set(existing["ids"])

    # Keep only missing chunks
    new_documents = []
    new_ids = []

    for chunk, chunk_id in zip(chunks_to_add, chunk_ids):

        if chunk_id not in existing_ids:
            new_documents.append(chunk)
            new_ids.append(chunk_id)

    # Insert only missing chunks
    if new_documents:
        vector_store.add_documents(
            documents=new_documents,
            ids=new_ids
        )

        print(
            f"Successfully added {len(new_documents)} new chunks."
        )
    else:
        print("All chunks already exist.")

    return len(new_documents)