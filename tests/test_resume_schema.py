
import pytest

from src.document_analyzer.schema import ResumeInformation


def test_valid_resume():
    resume = ResumeInformation(
        candidate_name="Arun Kumar",
        email="arun@example.com",
        skills=["Python", "SQL"],
        years_of_experience=2,
        education=["Bachelor of Computer Science"],
        strengths=["Python development"],
        gaps=["No certifications mentioned"]
    )

    assert resume.candidate_name == "Arun Kumar"
    assert len(resume.skills) == 2
    assert resume.years_of_experience == 2


def test_missing_information():
    resume = ResumeInformation(
        candidate_name=None,
        skills=[],
        years_of_experience=None
    )

    assert resume.candidate_name is None
    assert resume.skills == []
    assert resume.years_of_experience is None


def test_negative_experience():
    with pytest.raises(ValueError):
        ResumeInformation(
            candidate_name="Test",
            years_of_experience=-2
        )
