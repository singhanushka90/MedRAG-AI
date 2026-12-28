import asyncio
import time

from dotenv import load_dotenv
from groq import BadRequestError, RateLimitError
from langchain_groq import ChatGroq
from deepeval.models import DeepEvalBaseLLM


load_dotenv()


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):

        self.model = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0
        )

        self.max_retries = 2

    def load_model(self):
        return self.model

    def get_model_name(self):
        return "Groq GPT OSS 20B"

    def generate(self, prompt: str, schema=None):

        model = self.load_model()

        # Structured output
        if schema:

            structured_model = model.with_structured_output(
                schema,
                method="json_schema",
                strict=True
            )

            for attempt in range(self.max_retries):

                try:
                    return structured_model.invoke(prompt)

                except BadRequestError as e:

                    if "json_validate_failed" not in str(e):
                        raise

                    if attempt == self.max_retries - 1:
                        raise

                    print(
                        "\nGroq returned invalid structured JSON. "
                        "Retrying once..."
                    )

                    time.sleep(3)

                except RateLimitError:

                    if attempt == self.max_retries - 1:
                        raise

                    print(
                        "\nGroq rate limit reached. "
                        "Waiting before retry..."
                    )

                    time.sleep(10)

        # Normal text output
        response = model.invoke(prompt)

        return response.content

    async def a_generate(self, prompt: str, schema=None):

        model = self.load_model()

        # Structured output
        if schema:

            structured_model = model.with_structured_output(
                schema,
                method="json_schema",
                strict=True
            )

            for attempt in range(self.max_retries):

                try:
                    return await structured_model.ainvoke(prompt)

                except BadRequestError as e:

                    if "json_validate_failed" not in str(e):
                        raise

                    if attempt == self.max_retries - 1:
                        raise

                    print(
                        "\nGroq returned invalid structured JSON. "
                        "Retrying once..."
                    )

                    await asyncio.sleep(3)

                except RateLimitError:

                    if attempt == self.max_retries - 1:
                        raise

                    print(
                        "\nGroq rate limit reached. "
                        "Waiting before retry..."
                    )

                    await asyncio.sleep(10)

        # Normal text output
        response = await model.ainvoke(prompt)

        return response.content