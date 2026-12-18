
import json
from pathlib import Path

from src.rag.answer_generator import ask_question

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVALUATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_questions.json"
)

REPORT_FOLDER = (
    PROJECT_ROOT
    / "reports"
    / "rag"
)

REPORT_FOLDER.mkdir(parents=True, exist_ok=True)


def evaluate_rag():
    with open(
        EVALUATION_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        questions = json.load(file)

    results = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        expected_answer = item["expected_answer"]

        print(f"\nQuestion {index}/{len(questions)}")
        print("Question:", question)

        try:
            response = ask_question(question)
            generated_answer = response["answer"]

            result = {
                "question": question,
                "expected_answer": expected_answer,
                "generated_answer": generated_answer,
                "sources": response["sources"],
                "status": "completed"
            }

        except Exception as error:
            result = {
                "question": question,
                "expected_answer": expected_answer,
                "generated_answer": None,
                "sources": [],
                "status": "failed",
                "error": str(error)
            }

        results.append(result)

        print("Expected:", expected_answer)
        print("Generated:", result["generated_answer"])
        print("Status:", result["status"])

    completed = sum(
        result["status"] == "completed"
        for result in results
    )

    failed = len(results) - completed

    report = {
        "total_questions": len(questions),
        "completed": completed,
        "failed": failed,
        "results": results
    }

    report_path = REPORT_FOLDER / "rag_evaluation.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nRAG EVALUATION SUMMARY")
    print("=" * 45)
    print("Total questions:", len(questions))
    print("Completed:", completed)
    print("Failed:", failed)
    print("Report saved:", report_path)


if __name__ == "__main__":
    evaluate_rag()
