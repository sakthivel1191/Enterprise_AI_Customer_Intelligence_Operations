
import logging

from fastapi import APIRouter, Depends, HTTPException, Path

from src.api.security import verify_api_key

from src.agent.cost_tracker import get_usage_summary

from src.agent.usage_limits import (
    check_session_limits,
    get_remaining_session_budget
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/agent",
    tags=["Agent Usage"],
    dependencies=[Depends(verify_api_key)]
)


@router.get("/usage/{session_id}")
def get_agent_usage(
    session_id: str = Path(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$"
    )
):
    try:
        usage = get_usage_summary(session_id)

        limits = check_session_limits(session_id)

        remaining = get_remaining_session_budget(session_id)

        return {
            "session_id": session_id,
            "usage": usage,
            "limits": limits,
            "remaining_budget": remaining
        }

    except Exception:
        logger.exception("Failed to retrieve agent usage")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve agent usage."
        )
