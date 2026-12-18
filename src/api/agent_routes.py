
from fastapi import APIRouter, HTTPException, Depends, Request, Response
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field

from src.api.security import verify_api_key
from src.api.rate_limiter import limiter

from src.agent.input_validator import (
    validate_user_message,
    validate_session_id
)

from src.agent.session_manager import create_session
from src.agent.response_formatter import format_agent_error
from src.agent.audit_logger import log_agent_error
from src.agent.context_manager import build_conversation_context

from src.database.connection import get_database
from src.database.crud import (
    create_conversation,
    save_message
)

router = APIRouter(
    prefix="/agent",
    tags=["Agent"]
)


class AgentRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=5000
    )

    session_id: str = Field(
        default="session-001",
        min_length=1,
        max_length=64
    )


@router.post("/run")
@limiter.limit("10/minute")
def run_agent(
    request: Request,
    response: Response,
    agent_request: AgentRequest,
    authenticated: bool = Depends(verify_api_key),
    db: Session = Depends(get_database)
):

    message_valid, message_result = validate_user_message(
        agent_request.message
    )

    session_valid, session_result = validate_session_id(
        agent_request.session_id
    )

    if not message_valid:
        raise HTTPException(
            status_code=400,
            detail=message_result
        )

    if not session_valid:
        raise HTTPException(
            status_code=400,
            detail=session_result
        )

    try:
        create_session(session_result)

        create_conversation(
            db,
            session_result
        )

        conversation_context = build_conversation_context(
            db,
            session_result
        )

        save_message(
            db,
            session_result,
            "user",
            message_result
        )

        from src.agent.react_agent import run_agent as execute_agent

        agent_result = execute_agent(
            message_result,
            session_id=session_result,
            conversation_context=conversation_context
        )

        if not isinstance(agent_result, dict):
            agent_result = {
                "status": "completed",
                "answer": str(agent_result)
            }

        answer = agent_result.get(
            "answer",
            agent_result.get("message", "No response generated.")
        )

        if answer:
            save_message(
                db,
                session_result,
                "assistant",
                str(answer)
            )

        return {
            "status": agent_result.get("status", "completed"),
            "answer": answer,
            "session_id": session_result,
            "iterations": agent_result.get("iterations", 0),
            "activity": agent_result.get("activity", []),
            "pending_approvals": agent_result.get(
                "pending_approvals",
                []
            ),
            "token_usage": agent_result.get("token_usage", {}),
            "cost_summary": agent_result.get("cost_summary", {}),
            "usage_tracking_errors": agent_result.get(
                "usage_tracking_errors",
                []
            ),
            "error_type": agent_result.get("error_type"),
            "attempts": agent_result.get("attempts"),
            "usage": agent_result.get("usage")
        }

    except HTTPException:
        raise

    except Exception as error:
        db.rollback()

        log_agent_error(
            error,
            session_id=session_result
        )

        return format_agent_error(
            error,
            session_result
        )
