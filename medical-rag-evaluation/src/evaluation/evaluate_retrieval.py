from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric
)

from deepeval.test_case import LLMTestCase
import time
from groq import RateLimitError
from src.evaluation.dataset import load_golden_dataset
from src.evaluation.groq_judge import GroqJudge
from src.retrieval.hybrid_retriever import retrieve_hybrid_documents
from src.reranking.reranker import rerank_documents


def evaluate_retrieval():

    dataset = load_golden_dataset()

    judge = GroqJudge()

    recall_metric = ContextualRecallMetric(
        model=judge,
        threshold=None,
        include_reason=True,
        async_mode=False
    )

    precision_metric = ContextualPrecisionMetric(
        model=judge,
        threshold=None,
        include_reason=True,
        async_mode=False
    )

    recall_scores = []
    precision_scores = []

    for index, item in enumerate(dataset, start=1):

        query = item["input"]

        print(f"\n{'=' * 50}")
        print(f"Test Case {index}: {query}")

        
        retrieved_documents = retrieve_hybrid_documents(
            query,
            top_k=3,
            source="synthetic_cbc_medical_report.pdf"
        )
        retrieved_documents=rerank_documents(query,retrieved_documents,top_k=3)

        retrieval_context = [
            document["content"]
            for document in retrieved_documents
        ]
        print("\nRetrieved Contexts:")

        for i, document in enumerate(retrieved_documents, start=1):
            print(f"\nChunk {i}:")
            print(document["metadata"].get("source"))
            print(document["content"])

       
        test_case = LLMTestCase(
            input=query,

            # Placeholder: this project currently evaluates
            # retrieval only, not answer generation.
            actual_output=item["expected_output"],

            expected_output=item["expected_output"],

            context=item["expected_context"],

            retrieval_context=retrieval_context
        )

        
        measure_with_retry(recall_metric,test_case)
        time.sleep(3)

        recall_score = recall_metric.score
        recall_scores.append(recall_score)

        print("\nContextual Recall:", recall_score)
        print("Recall Reason:", recall_metric.reason)

        measure_with_retry(precision_metric,test_case)
        time.sleep(3)
        

        precision_score = precision_metric.score
        precision_scores.append(precision_score)

        print("\nContextual Precision:", precision_score)
        print("Precision Reason:", precision_metric.reason)

    print("\n" + "=" * 50)
    print("FINAL RETRIEVAL EVALUATION")

    print(
        "Average Contextual Recall:",
        sum(recall_scores) / len(recall_scores)
    )

    print(
        "Average Contextual Precision:",
        sum(precision_scores) / len(precision_scores)
    )


def measure_with_retry(metric, test_case, max_retries=3):

    for attempt in range(max_retries):

        try:
            metric.measure(test_case)
            return

        except RateLimitError:

            if attempt == max_retries - 1:
                raise

            wait_time = 10 * (attempt + 1)

            print(
                f"\nGroq rate limit reached. "
                f"Waiting {wait_time} seconds..."
            )

            time.sleep(wait_time)

if __name__ == "__main__":
    evaluate_retrieval()