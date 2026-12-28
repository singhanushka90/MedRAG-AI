import json
import time
from pathlib import Path
from groq import RateLimitError

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    HallucinationMetric
)

from deepeval.test_case import LLMTestCase

from src.retrieval.hybrid_retriever import retrieve_hybrid_documents
from src.reranking.reranker import rerank_documents
from src.generation.llm_generator import generate_answer
from src.evaluation.groq_judge import GroqJudge
from src.evaluation.dataset import load_golden_dataset


# 1. Initialize Judge
judge = GroqJudge()


# 2. Initialize Metrics
faithfulness_metric = FaithfulnessMetric(
    model=judge,
    threshold=None,
    include_reason=True,
    async_mode=False
)

answer_relevancy_metric = AnswerRelevancyMetric(
    model=judge,
    threshold=None,
    include_reason=True,
    async_mode=False
)

hallucination_metric = HallucinationMetric(
    model=judge,
    threshold=None,
    include_reason=True,
    async_mode=False
)


# 3. Load Dataset
dataset = load_golden_dataset()


# 4. Results File
RESULT_PATH = Path("generation_evaluation_results.json")

if RESULT_PATH.exists():
    with open(RESULT_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)
else:
    results = []

completed_cases = {
    result["test_case"] for result in results
}

print("Already completed cases:", sorted(completed_cases))

# 5. Daily Quota Detection
class DailyQuotaExceeded(Exception):
    pass


def check_daily_quota(error):

    message = str(error).lower()

    if "requests per day" in message or "rpd" in message:
        raise DailyQuotaExceeded(
            "Groq daily request limit exhausted."
        ) from error


# 6. Retry Helper
def measure_with_retry(metric, test_case, max_retries=3):

    for attempt in range(max_retries):

        try:
            metric.measure(test_case)
            return

        except RateLimitError as error:

            check_daily_quota(error)

            if attempt == max_retries - 1:
                raise

            wait_time = 10 * (attempt + 1)

            print(f"Rate limit reached. Waiting {wait_time} seconds...")
            time.sleep(wait_time)


# 7. Save Results
def save_results():

    with open(RESULT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nProgress saved: {RESULT_PATH}")


# 8. Evaluation Loop
for index, item in enumerate(dataset, start=1):

    if index in completed_cases:
        print(f"Skipping Test Case {index}: {item['input']}")
        continue

    query = item["input"]

    print("\n" + "=" * 50)
    print(f"Test Case {index}: {query}")
    print("=" * 50)

    try:

        # Retrieval
        documents = retrieve_hybrid_documents(
            query,
            top_k=3,
            source="synthetic_cbc_medical_report.pdf"
        )

        # Reranking
        reranked_documents = rerank_documents(
            query,
            documents,
            top_k=3
        )

        # Generation
        answer = generate_answer(
            query,
            reranked_documents
        )

        retrieval_context = [
            document["content"]
            for document in reranked_documents
        ]

        test_case = LLMTestCase(
            input=query,
            actual_output=answer,
            expected_output=item["expected_output"],
            retrieval_context=retrieval_context,
            context=item["expected_context"]
        )

        # Faithfulness
        measure_with_retry(faithfulness_metric, test_case)
        faithfulness_score = faithfulness_metric.score
        faithfulness_reason = faithfulness_metric.reason

        time.sleep(3)

        # Answer Relevancy
        measure_with_retry(answer_relevancy_metric, test_case)
        relevancy_score = answer_relevancy_metric.score
        relevancy_reason = answer_relevancy_metric.reason

        time.sleep(3)

        # Hallucination
        measure_with_retry(hallucination_metric, test_case)
        hallucination_score = hallucination_metric.score
        hallucination_reason = hallucination_metric.reason

        # Store completed case
        case_result = {
            "test_case": index,
            "question": query,
            "answer": answer,
            "faithfulness": faithfulness_score,
            "faithfulness_reason": faithfulness_reason,
            "answer_relevancy": relevancy_score,
            "answer_relevancy_reason": relevancy_reason,
            "hallucination": hallucination_score,
            "hallucination_reason": hallucination_reason
        }

        results.append(case_result)

        # Save after every completed case
        save_results()

        print("\nGenerated Answer:", answer)
        print("Faithfulness:", faithfulness_score)
        print("Answer Relevancy:", relevancy_score)
        print("Hallucination:", hallucination_score)

    except DailyQuotaExceeded:

        print("\nGroq daily quota exhausted.")
        print("Evaluation stopped safely.")
        break

    except RateLimitError as error:

        print("\nGroq rate limit could not be resolved.")
        print("Evaluation stopped safely:", error)
        break


# 9. Final Results
print("\n" + "=" * 50)
print("GENERATION EVALUATION SUMMARY")
print("=" * 50)

completed_cases = len(results)

print("Completed Test Cases:", completed_cases)
print("Total Test Cases:", len(dataset))

if completed_cases > 0:

    average_faithfulness = sum(
        r["faithfulness"] for r in results
    ) / completed_cases

    average_relevancy = sum(
        r["answer_relevancy"] for r in results
    ) / completed_cases

    average_hallucination = sum(
        r["hallucination"] for r in results
    ) / completed_cases

    print("Average Faithfulness:", average_faithfulness)
    print("Average Answer Relevancy:", average_relevancy)
    print("Average Hallucination:", average_hallucination)

else:
    print("No new test cases completed in this run.")

print("=" * 50)