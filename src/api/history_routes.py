
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.api.security import verify_api_key

from src.database.connection import get_database
from src.database.crud import get_conversation_messages

from src.agent.input_validator import validate_session_id

router = APIRouter(
    prefix="/history",
    tags=["Conversation History"]
)


@router.get("/{session_id}")
def get_chat_history(
    session_id: str,
    authenticated: bool = Depends(verify_api_key),
    db: Session = Depends(get_database)
):

    session_valid, session_result = validate_session_id(
        session_id
    )

    if not session_valid:
        raise HTTPException(
            status_code=400,
            detail=session_result
        )

    try:

        messages = get_conversation_messages(
            db,
            session_result
        )

        return {
            "status": "success",
            "session_id": session_result,
            "total_messages": len(messages),
            "messages": messages
        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation history."
        )
