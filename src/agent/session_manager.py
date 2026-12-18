
import json
import logging
import os
import re
import tempfile
import threading

from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SESSION_FILE = PROJECT_ROOT / "data" / "processed" / "agent_sessions.json"

logger = logging.getLogger(__name__)

SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

SESSION_LOCK = threading.RLock()


def validate_session_id(session_id):
    if (
        not isinstance(session_id, str)
        or not SESSION_ID_PATTERN.fullmatch(session_id)
    ):
        raise ValueError("Invalid session ID.")

    return session_id


def current_timestamp():
    return datetime.now(timezone.utc).isoformat()


def load_sessions():
    if not SESSION_FILE.exists():
        return {}

    try:
        with open(SESSION_FILE, "r", encoding="utf-8") as file:
            sessions = json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        logger.exception(
            "Unable to load agent sessions: %s",
            type(error).__name__
        )
        raise ValueError("Unable to load session data.") from error

    if not isinstance(sessions, dict):
        raise ValueError("Session data must be a JSON object.")

    for session_id, metadata in sessions.items():
        validate_session_id(session_id)

        if (
            not isinstance(metadata, dict)
            or not isinstance(metadata.get("created_at"), str)
            or not isinstance(metadata.get("updated_at"), str)
        ):
            raise ValueError("Session data contains invalid metadata.")

    return sessions


def save_sessions(sessions):
    if not isinstance(sessions, dict):
        raise TypeError("Sessions must be a dictionary.")

    for session_id, metadata in sessions.items():
        validate_session_id(session_id)

        if (
            not isinstance(metadata, dict)
            or not isinstance(metadata.get("created_at"), str)
            or not isinstance(metadata.get("updated_at"), str)
        ):
            raise ValueError("Invalid session metadata.")

    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=SESSION_FILE.parent,
            suffix=".tmp",
            delete=False
        ) as file:
            temporary_path = Path(file.name)

            json.dump(
                sessions,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, SESSION_FILE)

    except (OSError, TypeError, ValueError):
        if temporary_path and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)
        raise


def create_session(session_id):
    validate_session_id(session_id)

    with SESSION_LOCK:
        sessions = load_sessions()

        if session_id in sessions:
            sessions[session_id]["updated_at"] = current_timestamp()
            save_sessions(sessions)
            return sessions[session_id].copy()

        timestamp = current_timestamp()

        sessions[session_id] = {
            "created_at": timestamp,
            "updated_at": timestamp
        }

        save_sessions(sessions)

        return sessions[session_id].copy()


def get_session(session_id):
    validate_session_id(session_id)

    with SESSION_LOCK:
        sessions = load_sessions()
        metadata = sessions.get(session_id)

        return metadata.copy() if metadata else None


def update_session(session_id):
    validate_session_id(session_id)

    with SESSION_LOCK:
        sessions = load_sessions()

        if session_id not in sessions:
            return create_session(session_id)

        sessions[session_id]["updated_at"] = current_timestamp()

        save_sessions(sessions)

        return sessions[session_id].copy()


def delete_session(session_id):
    validate_session_id(session_id)

    with SESSION_LOCK:
        sessions = load_sessions()

        if session_id not in sessions:
            return {
                "status": "not_found",
                "session_id": session_id
            }

        del sessions[session_id]

        save_sessions(sessions)

        return {
            "status": "deleted",
            "session_id": session_id
        }


if __name__ == "__main__":
    print("SESSION MANAGER")
    print("Session metadata storage configured.")
    print("Conversation messages are stored in PostgreSQL.")
