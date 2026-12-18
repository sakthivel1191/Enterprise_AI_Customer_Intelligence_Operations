import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from src.agent.guardrails import redact_sensitive_information
AUDIT_FILE = Path("reports/agent/agent_audit.log")
AUDIT_LOCK = threading.Lock()
logger = logging.getLogger(__name__)
def get_timestamp():
    return datetime.now(timezone.utc).isoformat()
def sanitize_value(value):
    if isinstance(value, str):
        return redact_sensitive_information(value)
    if isinstance(value, dict):
        return {
            str(key): sanitize_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [
            sanitize_value(item)
            for item in value
        ]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_sensitive_information(str(value))
def normalize_details(details):
    if details is None:
        return {}
    if not isinstance(details, dict):
        return {
            "value": sanitize_value(details)
        }
    return sanitize_value(details)
def log_agent_activity(event, details=None, session_id=None):
    record = {
        "timestamp": get_timestamp(),
        "event": sanitize_value(event),
        "session_id": sanitize_value(session_id),
        "details": normalize_details(details)
    }
    _write_record(record)
def log_tool_execution(
    tool_name,
    status,
    details=None,
    session_id=None
):
    record = {
        "timestamp": get_timestamp(),
        "event": "tool_execution",
        "session_id": sanitize_value(session_id),
        "tool": sanitize_value(tool_name),
        "status": sanitize_value(status),
        "details": normalize_details(details)
    }
    _write_record(record)
def log_approval(
    action_id,
    status,
    details=None,
    session_id=None
):
    record = {
        "timestamp": get_timestamp(),
        "event": "approval",
        "session_id": sanitize_value(session_id),
        "action_id": sanitize_value(action_id),
        "status": sanitize_value(status),
        "details": normalize_details(details)
    }
    _write_record(record)
def log_agent_error(error, session_id=None, details=None):
    record = {
        "timestamp": get_timestamp(),
        "event": "agent_error",
        "session_id": sanitize_value(session_id),
        "error_type": type(error).__name__,
        "error_message": redact_sensitive_information(
            str(error)
        ),
        "details": normalize_details(details)
    }
    _write_record(record)
def _write_record(record):
    try:
        AUDIT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        serialized_record = json.dumps(
            record,
            ensure_ascii=False,
            default=str
        )
        with AUDIT_LOCK:
            with AUDIT_FILE.open("a",encoding="utf-8") as file:
                file.write(serialized_record + "\n")
                file.flush()
    except OSError:
        logger.exception(
            "Unable to write agent audit record."
        )
if __name__ == "__main__":
    print("AGENT AUDIT LOGGER")
    print("Audit logging configured.")
