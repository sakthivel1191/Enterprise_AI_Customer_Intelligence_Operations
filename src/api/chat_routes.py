
import asyncio
import json

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request
)

from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.security import verify_api_key
from src.api.rate_limiter import limiter

from src.database.connection import get_database

from src.database.crud import (
    create_conversation,
    save_message
)

from src.agent.input_validator import (
    validate_user_message,
    validate_session_id
)

from src.agent.context_manager import (
    build_conversation_context,
    format_context_for_agent
)

from src.rag.answer_generator import ask_question

router = APIRouter(
    prefix="/chat",
    tags=["Streaming Chat"]
)


class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=5000
    )

    session_id: str = Field(
        default="session-001",
        min_length=1,
        max_length=64
    )


async def generate_chat_response(
    message,
    session_id,
    db,
    conversation_context
):

    try:

        context_text = format_context_for_agent(
            conversation_context
        )

        enhanced_question = message

        if context_text:

            enhanced_question = (
                "Previous conversation context:\n"
                + context_text
                + "\n\nCurrent user question:\n"
                + message
            )

        result = await asyncio.to_thread(
            ask_question,
            enhanced_question
        )

        if isinstance(result, dict):

            if result.get("error"):
                raise RuntimeError(
                    "Knowledge assistant could not generate an answer."
                )

            answer = result.get(
                "answer",
                "No answer was generated."
            )

            sources = result.get(
                "sources",
                []
            )

        else:

            answer = str(result)
            sources = []

        if not isinstance(answer, str):
            answer = str(answer)

        save_message(
            db,
            session_id,
            "assistant",
            answer
        )

        chunk_size = 80

        for index in range(0, len(answer), chunk_size):

            chunk = answer[index:index + chunk_size]

            yield (
                "data: "
                + json.dumps({
                    "content": chunk
                })
                + "\n\n"
            )

        yield (
            "data: "
            + json.dumps({
                "sources": sources
            })
            + "\n\n"
        )

        yield "data: [DONE]\n\n"

    except Exception:

        db.rollback()

        error_data = json.dumps({
            "error": "Unable to generate a response. Please try again."
        })

        yield f"data: {error_data}\n\n"

    finally:

        db.close()


@router.post("/stream")
@limiter.limit("10/minute")
async def stream_chat(
    request: Request,
    chat_request: ChatRequest,
    authenticated: bool = Depends(verify_api_key),
    db: Session = Depends(get_database)
):

    message_valid, message_result = validate_user_message(
        chat_request.message
    )

    session_valid, session_result = validate_session_id(
        chat_request.session_id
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

    except Exception:

        db.rollback()
        db.close()

        raise HTTPException(
            status_code=500,
            detail="Unable to save conversation."
        )

    return StreamingResponse(
        generate_chat_response(
            message_result,
            session_result,
            db,
            conversation_context
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )
