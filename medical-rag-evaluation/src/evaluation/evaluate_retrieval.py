import json
import time
from pathlib import Path

from groq import RateLimitError

from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric
)

from deepeval.test_case import LLMTestCase

from src.evaluation.dataset import load_golden_dataset
from src.evaluation.groq_judge import GroqJudge
from src.retrieval.hybrid_retriever import retrieve_hybrid_documents
from src.reranking.reranker import rerank_documents


# 1. Results File Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULT_PATH = PROJECT_ROOT / "retrieval_evaluation_results.json"


# 2. Daily Quota Exception

class DailyQuotaExceeded(Exception):
    pass


# 3. Retry Helper

def measure_with_retry(metric, test_case, max_retries=3):

    for attempt in range(max_retries):

        try:
            metric.measure(test_case)
            return

        except RateLimitError as error:

            message = str(error).lower()

            if "requests per day" in message or "rpd" in message:
                raise DailyQuotaExceeded(
                    "Groq daily request limit exhausted."
                ) from error

            if attempt == max_retries - 1:
                raise

            wait_time = 10 * (attempt + 1)

            print(
                f"\nGroq rate limit reached. "
                f"Waiting {wait_time} seconds..."
            )

            time.sleep(wait_time)


# 4. Save Results

def save_results(results, dataset, recall_scores, precision_scores):

    completed_cases = len(results)

    average_recall = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores else 0
    )

    average_precision = (
        sum(precision_scores) / len(precision_scores)
        if precision_scores else 0
    )

    summary = {
        "total_test_cases": len(dataset),
        "completed_test_cases": completed_cases,
        "average_contextual_recall": average_recall,
        "average_contextual_precision": average_precision
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            {
                "summary": summary,
                "test_cases": results
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nRetrieval results saved successfully!")


# 5. Main Evaluation Function

def evaluate_retrieval():

    dataset = load_golden_dataset()

    judge = GroqJudge()

    # Initialize Metrics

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

    # Load Previous Results

    if RESULT_PATH.exists():

        with open(RESULT_PATH, "r", encoding="utf-8") as file:
            saved_data = json.load(file)

        if isinstance(saved_data, list):
            results = saved_data
        else:
            results = saved_data.get("test_cases", [])

    else:
        results = []

    # Identify Completed Cases

    completed_cases = {
        result["test_case"] for result in results
    }

    print("\nAlready completed cases:", sorted(completed_cases))

    # Restore Previous Scores

    recall_scores = []
    precision_scores = []

    for result in results:

        recall_scores.append(
            result["contextual_recall"]
        )

        precision_scores.append(
            result["contextual_precision"]
        )

    # Evaluation Loop

    for index, item in enumerate(dataset, start=1):

        if index in completed_cases:

            print(
                f"\nSkipping Test Case {index}: Already completed."
            )

            continue

        query = item["input"]

        print("\n" + "=" * 50)
        print(f"Test Case {index}: {query}")
        print("=" * 50)

        try:

            # Retrieval

            retrieved_documents = retrieve_hybrid_documents(
                query,
                top_k=3,
                source="synthetic_cbc_medical_report.pdf"
            )

            # Reranking

            retrieved_documents = rerank_documents(
                query,
                retrieved_documents,
                top_k=3
            )

            retrieval_context = [
                document["content"]
                for document in retrieved_documents
            ]

            print("\nRetrieved Contexts:")

            for i, document in enumerate(
                retrieved_documents,
                start=1
            ):

                print(f"\nChunk {i}:")
                print(document["metadata"].get("source"))
                print(document["content"])

            # Create Test Case

            test_case = LLMTestCase(
                input=query,

                # Placeholder for retrieval-only evaluation
                actual_output=item["expected_output"],

                expected_output=item["expected_output"],

                context=item["expected_context"],

                retrieval_context=retrieval_context
            )

            # Contextual Recall

            measure_with_retry(
                recall_metric,
                test_case
            )

            recall_score = recall_metric.score
            recall_reason = recall_metric.reason

            recall_scores.append(recall_score)

            print("\nContextual Recall:", recall_score)
            print("Recall Reason:", recall_reason)

            time.sleep(3)

            # Contextual Precision

            measure_with_retry(
                precision_metric,
                test_case
            )

            precision_score = precision_metric.score
            precision_reason = precision_metric.reason

            precision_scores.append(precision_score)

            print("\nContextual Precision:", precision_score)
            print("Precision Reason:", precision_reason)

            # Store Result

            case_result = {
                "test_case": index,
                "question": query,
                "contextual_recall": recall_score,
                "recall_reason": recall_reason,
                "contextual_precision": precision_score,
                "precision_reason": precision_reason
            }

            results.append(case_result)

            # Save After Every Completed Case

            save_results(
                results,
                dataset,
                recall_scores,
                precision_scores
            )

        except DailyQuotaExceeded:

            print("\nGroq daily quota exhausted.")
            print("Evaluation stopped safely.")
            break

        except RateLimitError as error:

            print("\nGroq rate limit could not be resolved.")
            print("Evaluation stopped safely:", error)
            break

    # Final Summary

    print("\n" + "=" * 50)
    print("FINAL RETRIEVAL EVALUATION")
    print("=" * 50)

    print("Completed Test Cases:", len(results))
    print("Total Test Cases:", len(dataset))

    average_recall = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores else 0
    )

    average_precision = (
        sum(precision_scores) / len(precision_scores)
        if precision_scores else 0
    )

    print("Average Contextual Recall:", average_recall)
    print("Average Contextual Precision:", average_precision)

    # Save Final Summary

    save_results(
        results,
        dataset,
        recall_scores,
        precision_scores
    )


if __name__ == "__main__":

    evaluate_retrieval()