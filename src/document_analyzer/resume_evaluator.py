
import json
import math

from pathlib import Path

from src.document_analyzer.document_reader import read_document


def evaluate_resume(resume_information, job_description):
    if not isinstance(resume_information, dict):
        raise ValueError("Resume information must be a dictionary.")

    if not isinstance(job_description, dict):
        raise ValueError("Job description must be a dictionary.")

    required_fields = {
        "required_skills",
        "required_experience"
    }

    missing_fields = required_fields - job_description.keys()

    if missing_fields:
        raise ValueError(
            f"Job description is missing fields: {sorted(missing_fields)}"
        )

    required_skills = job_description["required_skills"]

    if not isinstance(required_skills, list):
        raise ValueError("Required skills must be a list.")

    if not all(
        isinstance(skill, str) and skill.strip()
        for skill in required_skills
    ):
        raise ValueError("Every required skill must be a non-empty string.")

    required_skills = list(
        dict.fromkeys(
            skill.strip().casefold()
            for skill in required_skills
        )
    )

    candidate_skills = resume_information.get("skills", [])

    if not isinstance(candidate_skills, list):
        raise ValueError("Candidate skills must be a list.")

    if not all(
        isinstance(skill, str) and skill.strip()
        for skill in candidate_skills
    ):
        raise ValueError("Every candidate skill must be a non-empty string.")

    candidate_skills = {
        skill.strip().casefold()
        for skill in candidate_skills
    }

    matching_skills = [
        skill for skill in required_skills
        if skill in candidate_skills
    ]

    missing_skills = [
        skill for skill in required_skills
        if skill not in candidate_skills
    ]

    skill_score = (
        len(matching_skills) / len(required_skills) * 100
        if required_skills else 0
    )

    required_experience = job_description["required_experience"]
    candidate_experience = resume_information.get(
        "years_of_experience"
    )

    if (
        isinstance(required_experience, bool)
        or not isinstance(required_experience, (int, float))
        or not math.isfinite(required_experience)
        or required_experience < 0
    ):
        raise ValueError("Required experience must be a non-negative number.")

    if candidate_experience is not None:
        if (
            isinstance(candidate_experience, bool)
            or not isinstance(candidate_experience, (int, float))
            or not math.isfinite(candidate_experience)
            or candidate_experience < 0
        ):
            raise ValueError("Candidate experience must be a non-negative number.")

    if candidate_experience is None:
        experience_score = 0
    elif required_experience == 0:
        experience_score = 100
    else:
        experience_score = min(
            candidate_experience / required_experience * 100,
            100
        )

    suitability_score = (
        skill_score * 0.7
        + experience_score * 0.3
    )

    strengths = resume_information.get("strengths", [])
    gaps = resume_information.get("gaps", [])

    if not isinstance(strengths, list):
        raise ValueError("Resume strengths must be a list.")

    if not isinstance(gaps, list):
        raise ValueError("Resume gaps must be a list.")

    return {
        "candidate_name": resume_information.get("candidate_name"),
        "skill_match_percentage": round(skill_score, 2),
        "experience_match_percentage": round(experience_score, 2),
        "suitability_score": round(suitability_score, 2),
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "required_experience": required_experience,
        "candidate_experience": candidate_experience,
        "strengths": strengths,
        "gaps": gaps
    }


if __name__ == "__main__":
    from src.document_analyzer.llm_extractor import (
        extract_resume_information
    )

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    resume_path = (
        PROJECT_ROOT
        / "data"
        / "documents"
        / "sample_resume.txt"
    )

    resume_text = read_document(resume_path)

    resume_information = extract_resume_information(
        resume_text
    )

    job_description = {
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

    evaluation = evaluate_resume(
        resume_information,
        job_description
    )

    print("\nRESUME EVALUATION REPORT")
    print("=" * 45)

    print(
        json.dumps(
            evaluation,
            indent=4,
            ensure_ascii=False
        )
    )
