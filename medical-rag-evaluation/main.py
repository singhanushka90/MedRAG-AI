from src.retrieval.hybrid_retriever import retrieve_hybrid_documents
from src.reranking.reranker import rerank_documents
from src.generation.llm_generator import generate_answer


def main():

    print("\n===== Medical RAG Assistant =====")

    query = input("\nEnter your medical document question: ")

    if not query.strip():
        print("Please enter a valid question.")
        return

    # Step 1: Hybrid Retrieval
    print("\nRetrieving relevant documents...")

    documents = retrieve_hybrid_documents(
        query,
        top_k=3
    )

    if not documents:
        print("No relevant documents found.")
        return

    # Step 2: Reranking
    print("Reranking retrieved documents...")

    reranked_documents = rerank_documents(
        query,
        documents,
        top_k=3
    )

    # Step 3: Answer Generation
    print("Generating answer...")

    answer = generate_answer(
        query,
        reranked_documents
    )

    print("\n===== Final Answer =====")
    print(answer)


if __name__ == "__main__":
    main()