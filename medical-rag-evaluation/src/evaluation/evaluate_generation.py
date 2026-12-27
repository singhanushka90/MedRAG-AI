import time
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


# 1. Initialize Groq Judge
judge = GroqJudge()


# 2. Initialize Evaluation Metrics
faithfulness_metric = FaithfulnessMetric(
    model=judge,
    include_reason=True,
    async_mode=False
)

answer_relevancy_metric = AnswerRelevancyMetric(
    model=judge,
    include_reason=True,
    async_mode=False
)

hallucination_metric = HallucinationMetric(
    model=judge,
    include_reason=True,
    async_mode=False
)


# 3. Load Golden Dataset
dataset = load_golden_dataset()


# 4. Store scores
faithfulness_scores = []
relevancy_scores = []
hallucination_scores = []


# 5. Retry helper for Groq rate limits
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


# 6. Evaluation Loop
for index, item in enumerate(dataset, start=1):

    query = item["input"]

    print("\n" + "=" * 50)
    print(f"Test Case {index}: {query}")
    print("=" * 50)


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


    # Retrieved Context
    retrieval_context = [
        document["content"]
        for document in reranked_documents
    ]


    # Test Case
    test_case = LLMTestCase(
        input=query,
        actual_output=answer,
        retrieval_context=retrieval_context,
        context=retrieval_context
    )


    # Faithfulness Evaluation
    measure_with_retry(
        faithfulness_metric,
        test_case
    )

    faithfulness_score = faithfulness_metric.score
    faithfulness_scores.append(faithfulness_score)

    time.sleep(3)


    # Answer Relevancy Evaluation
    measure_with_retry(
        answer_relevancy_metric,
        test_case
    )

    relevancy_score = answer_relevancy_metric.score
    relevancy_scores.append(relevancy_score)

    time.sleep(3)


    # Hallucination Evaluation
    measure_with_retry(
        hallucination_metric,
        test_case
    )

    hallucination_score = hallucination_metric.score
    hallucination_scores.append(hallucination_score)

    time.sleep(3)


    # Print Results
    print("\nGenerated Answer:")
    print(answer)

    print("\nFaithfulness:", faithfulness_score)
    print("Faithfulness Reason:", faithfulness_metric.reason)

    print("\nAnswer Relevancy:", relevancy_score)
    print("Relevancy Reason:", answer_relevancy_metric.reason)

    print("\nHallucination:", hallucination_score)
    print("Hallucination Reason:", hallucination_metric.reason)


# 7. Calculate Average Scores
total_cases = len(dataset)

if total_cases > 0:

    average_faithfulness = (
        sum(faithfulness_scores) / total_cases
    )

    average_relevancy = (
        sum(relevancy_scores) / total_cases
    )

    average_hallucination = (
        sum(hallucination_scores) / total_cases
    )


    # 8. Final Results
    print("\n" + "=" * 50)
    print("FINAL GENERATION EVALUATION")
    print("=" * 50)

    print(
        "Average Faithfulness:",
        average_faithfulness
    )

    print(
        "Average Answer Relevancy:",
        average_relevancy
    )

    print(
        "Average Hallucination:",
        average_hallucination
    )

    print("=" * 50)

else:
    print("Golden Dataset is empty.")