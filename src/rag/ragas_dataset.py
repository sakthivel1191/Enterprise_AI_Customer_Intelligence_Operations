
import json
import logging
from pathlib import Path

from openai import RateLimitError

from src.rag.answer_generator import (
    generate_answer,
    prepare_safe_documents
)

from src.rag.enhanced_retriever import enhanced_search


PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUESTIONS_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_questions.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "ragas_dataset.json"
)

logger = logging.getLogger(__name__)


def normalize_question(question):

    if not isinstance(question, str):
        return ""

    return " ".join(
        question.strip().lower().split()
    )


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


def save_samples(samples):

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
                samples,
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


def validate_questions(questions):

    if not isinstance(questions, list):

        raise ValueError(
            "Questions file must contain a list"
        )

    validated = []

    seen_questions = set()

    for index, item in enumerate(questions):

        if not isinstance(item, dict):

            logger.warning(
                "Skipping invalid question at index %s",
                index
            )

            continue

        question = item.get("question")

        if not isinstance(question, str) or not question.strip():

            logger.warning(
                "Skipping empty question at index %s",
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

        reference = (
            item.get("reference_answer")
            or item.get("reference")
            or ""
        )

        if not isinstance(reference, str):
            reference = ""

        validated.append({
            "question": question,
            "reference": reference.strip()
        })

        seen_questions.add(
            normalized_question
        )

    return validated


def validate_saved_samples(samples):

    if not isinstance(samples, list):

        raise ValueError(
            "Saved RAGAS dataset must contain a list"
        )

    valid_samples = []

    for sample in samples:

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

        if not isinstance(question, str) or not question.strip():
            continue

        if not isinstance(response, str) or not response.strip():
            continue

        if not isinstance(contexts, list) or not contexts:
            continue

        if not all(
            isinstance(context, str) and context.strip()
            for context in contexts
        ):
            continue

        if not isinstance(reference, str):
            reference = ""

        valid_samples.append({
            "user_input": question.strip(),
            "reference": reference.strip(),
            "response": response.strip(),
            "retrieved_contexts": contexts
        })

    return valid_samples


def extract_contexts(documents):

    contexts = []

    seen_contexts = set()

    for document in documents:

        if not isinstance(document, dict):
            continue

        text = document.get("text")

        if not isinstance(text, str) or not text.strip():
            continue

        text = text.strip()

        if text in seen_contexts:
            continue

        contexts.append(text)

        seen_contexts.add(text)

    return contexts


def create_sample(item):

    question = item["question"]

    search_result = enhanced_search(
        question
    )

    if not isinstance(search_result, dict):

        raise ValueError(
            "Invalid response from enhanced retriever"
        )

    documents = search_result.get(
        "results",
        []
    )

    if not isinstance(documents, list):

        raise ValueError(
            "Retriever results must be a list"
        )

    safe_documents = prepare_safe_documents(
        documents
    )

    contexts = extract_contexts(
        safe_documents
    )

    if not contexts:

        logger.warning(
            "No safe retrieved contexts for question: %s",
            question
        )

        return None

    answer = generate_answer(
        question,
        safe_documents
    )

    if (
        not isinstance(answer, str)
        or not answer.strip()
        or answer == "I don't have information on that."
    ):

        logger.warning(
            "No usable answer for question: %s",
            question
        )

        return None

    return {
        "user_input": question,
        "reference": item["reference"],
        "response": answer.strip(),
        "retrieved_contexts": contexts
    }


def create_dataset():

    questions = validate_questions(
        load_json(QUESTIONS_FILE)
    )

    saved_samples = validate_saved_samples(
        load_json(
            OUTPUT_FILE,
            default=[]
        )
    )

    completed_questions = {
        normalize_question(sample["user_input"])
        for sample in saved_samples
    }

    print("\nRAGAS DATASET GENERATION")
    print("=" * 45)

    print(
        "Total questions:",
        len(questions)
    )

    print(
        "Already completed:",
        len(completed_questions)
    )

    for index, item in enumerate(
        questions,
        start=1
    ):

        question = item["question"]

        normalized_question = normalize_question(
            question
        )

        if normalized_question in completed_questions:

            print(
                f"\nSkipping {index}: already completed"
            )

            continue

        print(
            f"\nProcessing {index}/{len(questions)}"
        )

        print(
            "Question:",
            question
        )

        try:

            sample = create_sample(
                item
            )

            if sample is None:

                print(
                    "Sample could not be created. Skipping."
                )

                continue

            saved_samples.append(
                sample
            )

            save_samples(
                saved_samples
            )

            completed_questions.add(
                normalized_question
            )

            print(
                "Saved successfully."
            )

        except RateLimitError:

            save_samples(
                saved_samples
            )

            print(
                "\nOpenRouter rate limit reached."
            )

            print(
                "Completed results have been saved."
            )

            return

        except Exception:

            logger.exception(
                "Failed to generate dataset sample for: %s",
                question
            )

            continue

    save_samples(
        saved_samples
    )

    print("\nRAGAS DATASET CREATED")
    print("=" * 45)

    print(
        "Completed questions:",
        len(saved_samples)
    )

    print(
        "Total questions:",
        len(questions)
    )

    print(
        "Saved to:",
        OUTPUT_FILE
    )


if __name__ == "__main__":

    create_dataset()
