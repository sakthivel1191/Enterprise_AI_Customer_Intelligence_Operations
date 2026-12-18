
import math

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    EmailStr,
    field_validator
)


class ResumeInformation(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    candidate_name: str | None = None

    email: EmailStr | None = None

    skills: list[str] = Field(default_factory=list)

    years_of_experience: float | None = Field(
        default=None,
        ge=0
    )

    education: list[str] = Field(default_factory=list)

    strengths: list[str] = Field(default_factory=list)

    gaps: list[str] = Field(default_factory=list)

    @field_validator("candidate_name", mode="before")
    @classmethod
    def validate_candidate_name(cls, value):
        if isinstance(value, str):
            value = value.strip()

            if not value:
                return None

        return value

    @field_validator(
        "skills",
        "education",
        "strengths",
        "gaps"
    )
    @classmethod
    def validate_string_lists(cls, values):
        if not all(
            isinstance(value, str) and value.strip()
            for value in values
        ):
            raise ValueError(
                "List fields must contain non-empty strings."
            )

        return [
            value.strip()
            for value in values
        ]

    @field_validator("years_of_experience")
    @classmethod
    def validate_experience(cls, value):
        if value is not None and not math.isfinite(value):
            raise ValueError(
                "Years of experience must be a finite number."
            )

        return value
