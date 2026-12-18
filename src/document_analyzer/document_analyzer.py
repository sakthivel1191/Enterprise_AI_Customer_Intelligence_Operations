
import json
import logging
import os

from pathlib import Path
from uuid import uuid4

from src.document_analyzer.llm_extractor import (
    extract_resume_information
)

from src.document_analyzer.resume_evaluator import (
    evaluate_resume
)

from src.document_analyzer.document_reader import (
    read_document
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_FOLDER = (
    PROJECT_ROOT
    / "reports"
    / "document_analysis"
)

DEFAULT_JOB_DESCRIPTION = {
    "job_title": "Python Developer",
    "required_skills": [
        "Python",
        "SQL",
        "FastAPI",
        "Django",
        "Machine Learning",
        "Docker",
        "Git"
    ],
    "required_experience": 3
}


def analyze_document(file_path, job_description=None):
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError("Document file was not found.")

    if job_description is None:
        job_description = DEFAULT_JOB_DESCRIPTION.copy()

    if not isinstance(job_description, dict) or not job_description:
        raise ValueError("A valid job description is required.")

    resume_text = read_document(file_path)

    if not isinstance(resume_text, str) or not resume_text.strip():
        raise ValueError("The document does not contain readable text.")

    resume_information = extract_resume_information(
        resume_text
    )

    if not isinstance(resume_information, dict):
        raise ValueError("Resume extraction returned an invalid result.")

    evaluation = evaluate_resume(
        resume_information,
        job_description
    )

    result = {
        "document_name": file_path.name,
        "extracted_information": resume_information,
        "evaluation": evaluation
    }

    REPORT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = REPORT_FOLDER / (
        f"{file_path.stem}_{uuid4().hex}_analysis.json"
    )

    temporary_report = report_path.with_suffix(".tmp")

    try:
        with temporary_report.open("x", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        os.replace(
            temporary_report,
            report_path
        )

    finally:
        temporary_report.unlink(missing_ok=True)

    logger.info("Analysis report saved: %s", report_path)

    return result


if __name__ == "__main__":
    file_path = (
        PROJECT_ROOT
        / "data"
        / "documents"
        / "sample_resume.txt"
    )

    result = analyze_document(file_path)

    print("\nDOCUMENT ANALYSIS REPORT")
   

    print(json.dumps(result, indent=4, ensure_ascii=False))
