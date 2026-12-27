from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-base"

_reranker = None


def load_reranker():
    global _reranker

    if _reranker is None:
        print("Loading Reranker Model...")

        _reranker = CrossEncoder(MODEL_NAME)

        print("Reranker Model Loaded Successfully.")

    return _reranker


def rerank_documents(query, documents, top_k=3):

    model = load_reranker()

    pairs = [
        (query, document["content"])
        for document in documents
    ]

    scores = model.predict(pairs)

    reranked_documents = []

    for document, score in zip(documents, scores):

        reranked_documents.append({
            **document,
            "reranker_score": float(score)
        })

    reranked_documents.sort(
        key=lambda x: x["reranker_score"],
        reverse=True
    )

    return reranked_documents[:top_k]