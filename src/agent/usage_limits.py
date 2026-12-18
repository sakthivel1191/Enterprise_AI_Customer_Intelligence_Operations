
import math
import os

from src.agent.cost_tracker import get_usage_summary


def load_token_limit():

    try:
        value = int(os.getenv("MAX_SESSION_TOKENS", "50000"))
    except ValueError as error:
        raise ValueError(
            "MAX_SESSION_TOKENS must be a valid integer."
        ) from error

    if value <= 0:
        raise ValueError(
            "MAX_SESSION_TOKENS must be greater than zero."
        )

    return value


def load_cost_limit():

    try:
        value = float(os.getenv("MAX_SESSION_COST", "1.0"))
    except ValueError as error:
        raise ValueError(
            "MAX_SESSION_COST must be a valid number."
        ) from error

    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            "MAX_SESSION_COST must be finite and greater than zero."
        )

    return value


MAX_SESSION_TOKENS = load_token_limit()
MAX_SESSION_COST = load_cost_limit()


def validate_session_id(session_id):

    if not isinstance(session_id, str):
        raise ValueError("Session ID must be a string.")

    session_id = session_id.strip()

    if not session_id or len(session_id) > 64:
        raise ValueError("Invalid session ID.")

    return session_id


def check_session_limits(session_id):

    try:
        session_id = validate_session_id(session_id)

    except ValueError as error:

        return {
            "allowed": False,
            "reason": str(error)
        }

    usage = get_usage_summary(session_id)

    total_tokens = usage["total_tokens"]
    estimated_cost = usage["estimated_cost"]

    if total_tokens >= MAX_SESSION_TOKENS:

        return {
            "allowed": False,
            "reason": "Session token limit reached.",
            "usage": usage,
            "limits": {
                "max_session_tokens": MAX_SESSION_TOKENS,
                "max_session_cost": MAX_SESSION_COST
            }
        }

    if estimated_cost >= MAX_SESSION_COST:

        return {
            "allowed": False,
            "reason": "Session cost limit reached.",
            "usage": usage,
            "limits": {
                "max_session_tokens": MAX_SESSION_TOKENS,
                "max_session_cost": MAX_SESSION_COST
            }
        }

    return {
        "allowed": True,
        "reason": "Session is within configured limits.",
        "usage": usage,
        "limits": {
            "max_session_tokens": MAX_SESSION_TOKENS,
            "max_session_cost": MAX_SESSION_COST
        }
    }


def get_remaining_session_budget(session_id):

    session_id = validate_session_id(session_id)

    usage = get_usage_summary(session_id)

    return {
        "remaining_tokens": max(
            0,
            MAX_SESSION_TOKENS - usage["total_tokens"]
        ),
        "remaining_cost": round(
            max(
                0,
                MAX_SESSION_COST - usage["estimated_cost"]
            ),
            8
        )
    }
