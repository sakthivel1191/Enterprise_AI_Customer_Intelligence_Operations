
import asyncio
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, RateLimitError

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "ragas_dataset.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "rag"
    / "ragas_evaluation.json"
)

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

MAX_OUTPUT_TOKENS = 2048

logger = logging.getLogger(__name__)


def load_json(file_path, default=None):

    if not file_path.exists():

        if default is not None:
            return default

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Invalid JSON file: {file_path}"
        ) from error


def save_results(results):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = OUTPUT_FILE.with_suffix(
        ".tmp"
    )

    try:

        with open(
            temporary_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

            file.flush()

        temporary_file.replace(
            OUTPUT_FILE
        )

    finally:

        if temporary_file.exists():
            temporary_file.unlink()


def normalize_question(question):

    if not isinstance(question, str):
        return ""

    return " ".join(
        question.strip().lower().split()
    )


def validate_dataset(samples):

    if not isinstance(samples, list):

        raise ValueError(
            "RAGAS dataset must contain a list"
        )

    valid_samples = []

    seen_questions = set()

    for index, sample in enumerate(samples):

        if not isinstance(sample, dict):
            continue

        question = sample.get("user_input")

        response = sample.get("response")

        contexts = sample.get(
            "retrieved_contexts"
        )

        reference = sample.get(
            "reference",
            ""
        )

        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(response, str)
            or not response.strip()
            or not isinstance(contexts, list)
            or not contexts
            or not all(
                isinstance(context, str) and context.strip()
                for context in contexts
            )
        ):

            logger.warning(
                "Skipping invalid dataset sample at index %s",
                index
            )

            continue

        question = question.strip()

        normalized_question = normalize_question(
            question
        )

        if normalized_question in seen_questions:

            logger.warning(
                "Skipping duplicate question: %s",
                question
            )

            continue

        if not isinstance(reference, str):
            reference = ""

        valid_samples.append({
            "user_input": question,
            "response": response.strip(),
            "retrieved_contexts": [
                context.strip()
                for context in contexts
            ],
            "reference": reference.strip()
        })

        seen_questions.add(
            normalized_question
        )

    return valid_samples


def validate_score(score):

    value = getattr(
        score,
        "value",
        score
    )

    value = float(value)

    if not 0.0 <= value <= 1.0:

        raise ValueError(
            f"RAGAS score must be between 0 and 1, received {value}"
        )

    return value


def is_valid_score(score):

    if isinstance(score, bool):
        return False

    if not isinstance(score, (int, float)):
        return False

    return 0.0 <= score <= 1.0


def get_or_create_result(results, question):

    normalized_question = normalize_question(
        question
    )

    for result in results:

        if (
            isinstance(result, dict)
            and normalize_question(
                result.get("user_input", "")
            ) == normalized_question
        ):

            return result

    result = {
        "user_input": question,
        "evaluation_complete": False
    }

    results.append(result)

    return result


def required_metrics(reference):

    if reference:

        return [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall"
        ]

    return [
        "faithfulness",
        "answer_relevancy"
    ]


def is_evaluation_complete(result, reference):

    if not isinstance(result, dict):
        return False

    if result.get("evaluation_complete") is not True:
        return False

    return all(
        is_valid_score(result.get(metric_name))
        for metric_name in required_metrics(reference)
    )


async def evaluate_dataset():

    load_dotenv()

    api_key = os.getenv(
        "OPENROUTER_API_KEY"
    )

    model_name = os.getenv(
        "OPENROUTER_MODEL",
        "openrouter/free"
    )

    if not api_key or not api_key.strip():

        raise ValueError(
            "OPENROUTER_API_KEY is missing from .env"
        )

    samples = validate_dataset(
        load_json(INPUT_FILE)
    )

    if not samples:

        raise ValueError(
            "No valid RAGAS samples found"
        )

    results = load_json(
        OUTPUT_FILE,
        default=[]
    )

    if not isinstance(results, list):

        raise ValueError(
            "Existing evaluation report must contain a list"
        )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
        timeout=120
    )

    try:

        evaluator_llm = llm_factory(
            model=model_name,
            client=client,
            max_tokens=MAX_OUTPUT_TOKENS
        )

        evaluator_embeddings = HuggingFaceEmbeddings(
            model=EMBEDDING_MODEL,
            device="cpu"
        )

        metrics = {
            "faithfulness": Faithfulness(
                llm=evaluator_llm
            ),

            "answer_relevancy": AnswerRelevancy(
                llm=evaluator_llm,
                embeddings=evaluator_embeddings
            ),

            "context_precision": ContextPrecision(
                llm=evaluator_llm
            ),

            "context_recall": ContextRecall(
                llm=evaluator_llm
            )
        }

        completed_questions = {
            normalize_question(result.get("user_input", ""))
            for result in results
            if isinstance(result, dict)
            and any(
                normalize_question(sample["user_input"])
                == normalize_question(result.get("user_input", ""))
                and is_evaluation_complete(
                    result,
                    sample["reference"]
                )
                for sample in samples
            )
        }

        print("\nRAGAS EVALUATION")
        print("=" * 50)

        print(
            "Total samples:",
            len(samples)
        )

        print(
            "Already evaluated:",
            len(completed_questions)
        )

        for index, sample in enumerate(
            samples,
            start=1
        ):

            question = sample["user_input"]

            result = get_or_create_result(
                results,
                question
            )

            if is_evaluation_complete(
                result,
                sample["reference"]
            ):

                print(
                    f"\nSkipping completed sample: {question}"
                )

                continue

            print(
                f"\nEvaluating {index}/{len(samples)}"
            )

            print(
                "Question:",
                question
            )

            result["evaluation_complete"] = False

            if sample["reference"]:

                metric_inputs = {
                    "faithfulness": {
                        "user_input": question,
                        "response": sample["response"],
                        "retrieved_contexts": sample["retrieved_contexts"]
                    },

                    "answer_relevancy": {
                        "user_input": question,
                        "response": sample["response"]
                    },

                    "context_precision": {
                        "user_input": question,
                        "reference": sample["reference"],
                        "retrieved_contexts": sample["retrieved_contexts"]
                    },

                    "context_recall": {
                        "user_input": question,
                        "reference": sample["reference"],
                        "retrieved_contexts": sample["retrieved_contexts"]
                    }
                }

            else:

                metric_inputs = {
                    "faithfulness": {
                        "user_input": question,
                        "response": sample["response"],
                        "retrieved_contexts": sample["retrieved_contexts"]
                    },

                    "answer_relevancy": {
                        "user_input": question,
                        "response": sample["response"]
                    }
                }

                result["context_precision"] = None
                result["context_recall"] = None

                result["reference_note"] = (
                    "Context precision and recall skipped "
                    "because no reference answer was supplied."
                )

            result["reference"] = sample["reference"]

            for metric_name, inputs in metric_inputs.items():

                existing_score = result.get(
                    metric_name
                )

                if is_valid_score(existing_score):
                    continue

                result[metric_name] = None

                print(
                    f"Calculating {metric_name}..."
                )

                try:

                    score = await metrics[
                        metric_name
                    ].ascore(
                        **inputs
                    )

                    score_value = validate_score(
                        score
                    )

                    result[metric_name] = score_value

                    result.pop(
                        metric_name + "_error",
                        None
                    )

                    print(
                        f"{metric_name}: {score_value:.4f}"
                    )

                    save_results(results)

                except RateLimitError:

                    save_results(results)

                    print(
                        "\nOpenRouter rate limit reached."
                    )

                    print(
                        "Progress has been saved."
                    )

                    return

                except Exception as error:

                    result[metric_name] = None

                    result[metric_name + "_error"] = str(
                        error
                    )

                    logger.exception(
                        "Metric %s failed for question: %s",
                        metric_name,
                        question
                    )

                    save_results(results)

            result["evaluation_complete"] = all(
                is_valid_score(
                    result.get(metric_name)
                )
                for metric_name in required_metrics(
                    sample["reference"]
                )
            )

            save_results(results)

            if result["evaluation_complete"]:

                print(
                    "Sample evaluation completed."
                )

            else:

                print(
                    "Some metrics failed. "
                    "This sample can be retried later."
                )

        print("\nRAGAS EVALUATION SUMMARY")
        print("=" * 50)

        completed_results = [
            result
            for result in results
            if isinstance(result, dict)
            and result.get("evaluation_complete") is True
        ]

        print(
            "Completed evaluations:",
            sum(
                1
                for sample in samples
                for result in completed_results
                if normalize_question(
                    sample["user_input"]
                ) == normalize_question(
                    result.get("user_input", "")
                )
                and is_evaluation_complete(
                    result,
                    sample["reference"]
                )
            )
        )

        print(
            "Total dataset samples:",
            len(samples)
        )

        print(
            "Report saved:",
            OUTPUT_FILE
        )

        for metric_name in metrics:

            scores = [
                result[metric_name]
                for result in completed_results
                if is_valid_score(
                    result.get(metric_name)
                )
            ]

            if scores:

                average = sum(scores) / len(scores)

                print(
                    f"{metric_name}: {average:.4f} "
                    f"(based on {len(scores)} samples)"
                )

            else:

                print(
                    f"{metric_name}: unavailable"
                )

        faithfulness_scores = [
            result["faithfulness"]
            for result in completed_results
            if is_valid_score(
                result.get("faithfulness")
            )
        ]

        if faithfulness_scores:

            average_faithfulness = (
                sum(faithfulness_scores)
                / len(faithfulness_scores)
            )

            print(
                "\nFaithfulness target (> 0.85):",
                "Achieved"
                if average_faithfulness > 0.85
                else "Not achieved"
            )

    finally:

        await client.close()


if __name__ == "__main__":

    asyncio.run(
        evaluate_dataset()
    )
