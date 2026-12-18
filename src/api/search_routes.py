
import asyncio
import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request
)

from pydantic import BaseModel, Field, field_validator

from src.api.security import verify_api_key
from src.api.rate_limiter import limiter
from src.rag.answer_generator import ask_question


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/search",
    tags=["Knowledge Search"]
)


class SearchRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        value = value.strip()

        if len(value) < 3:
            raise ValueError("Question must contain at least 3 characters.")

        return value


@router.post("/")
@limiter.limit("10/minute")
async def search_knowledge(
    request: Request,
    search_request: SearchRequest,
    authenticated: bool = Depends(verify_api_key)
):
    question = search_request.question

    try:
        result = await asyncio.to_thread(
            ask_question,
            question
        )

        if isinstance(result, dict):
            if result.get("error"):
                raise HTTPException(
                    status_code=503,
                    detail="Knowledge search is temporarily unavailable."
                )

            answer = result.get(
                "answer",
                "No answer was generated."
            )

            sources = result.get("sources", [])

        elif isinstance(result, str):
            answer = result
            sources = []

        else:
            raise HTTPException(
                status_code=503,
                detail="Knowledge search returned an invalid response."
            )

        if not isinstance(answer, str):
            raise HTTPException(
                status_code=503,
                detail="Knowledge search returned an invalid answer."
            )

        if not isinstance(sources, list):
            raise HTTPException(
                status_code=503,
                detail="Knowledge search returned invalid sources."
            )

        return {
            "status": "success",
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Knowledge search request failed")

        raise HTTPException(
            status_code=503,
            detail="Knowledge search failed. Please try again later."
        )
