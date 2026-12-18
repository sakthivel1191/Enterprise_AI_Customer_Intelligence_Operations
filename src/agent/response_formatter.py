
import logging

from datetime import datetime, timezone
from typing import Any


logger = logging.getLogger(__name__)

ALLOWED_STATUSES = {
    "success",
    "error",
    "pending_approval",
    "partial"
}


def make_json_safe(value: Any):
    if value is None or isinstance(value, (str, int, bool)):
        return value

    if isinstance(value, float):
        import math

        return value if math.isfinite(value) else None

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    return str(value)


def format_agent_response(
    answer,
    session_id,
    status="success",
    tool_calls=None,
    sources=None
):
    if not isinstance(answer, str):
        answer = str(answer)

    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("A valid session ID is required.")

    if status not in ALLOWED_STATUSES:
        raise ValueError("Invalid agent response status.")

    if tool_calls is None:
        tool_calls = []

    if sources is None:
        sources = []

    if not isinstance(tool_calls, (list, tuple)):
        raise TypeError("Tool calls must be a list.")

    if not isinstance(sources, (list, tuple)):
        raise TypeError("Sources must be a list.")

    return {
        "status": status,
        "session_id": session_id.strip(),
        "answer": answer,
        "tool_calls": make_json_safe(tool_calls),
        "sources": make_json_safe(sources),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


def format_agent_error(error, session_id):
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("A valid session ID is required.")

    if isinstance(error, BaseException):
        logger.error(
            "Agent request failed: %s",
            type(error).__name__
        )
    else:
        logger.error("Agent request failed.")

    return {
        "status": "error",
        "session_id": session_id.strip(),
        "answer": "The agent could not complete your request.",
        "error": "An internal error occurred while processing the request.",
        "tool_calls": [],
        "sources": [],
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


if __name__ == "__main__":
    print("AGENT RESPONSE FORMATTER TEST")

    response = format_agent_response(
        answer="Our total sales revenue is 579500.",
        session_id="session-001",
        tool_calls=["get_sales_summary"]
    )

    print(response)

    print("\nERROR RESPONSE")

    print(
        format_agent_error(
            "Example error",
            "session-001"
        )
    )
