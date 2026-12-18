import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
MEMORY_FILE = Path("data/processed/agent_memory.json")
MEMORY_LOCK = threading.RLock()
logger = logging.getLogger(__name__)
def load_memory():
    if not MEMORY_FILE.exists():
        return []
    try:
        with MEMORY_FILE.open("r", encoding="utf-8") as file:
            memory = json.load(file)
        if not isinstance(memory, list):
            raise ValueError("Memory data must be a JSON list.")
        return [
            item
            for item in memory
            if isinstance(item, dict)
            and isinstance(item.get("session_id"), str)
            and isinstance(item.get("content"), str)
            and isinstance(item.get("category"), str)
        ]
    except (json.JSONDecodeError, OSError, ValueError) as error:
        raise RuntimeError(
            "Unable to load valid long-term memory."
        ) from error
def save_memory(memory):
    if not isinstance(memory, list):
        raise ValueError("Memory must be a list.")
    MEMORY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    temporary_file = MEMORY_FILE.with_name(
        MEMORY_FILE.name + ".tmp"
    )
    try:
        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                memory,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )
            file.flush()
        temporary_file.replace(MEMORY_FILE)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()
def validate_session_id(session_id):
    if not isinstance(session_id, str):
        raise ValueError("Session ID must be a string.")
    session_id = session_id.strip()
    if not session_id or len(session_id) > 64:
        raise ValueError("Invalid session ID.")
    return session_id
def add_long_term_memory(
    session_id,
    content,
    category="general"
):
    session_id = validate_session_id(session_id)
    if not isinstance(content, str) or not content.strip():
        return {
            "error": "Memory content cannot be empty."
        }
    if not isinstance(category, str) or not category.strip():
        raise ValueError("Memory category must be a non-empty string.")
    record = {
        "session_id": session_id,
        "content": content.strip(),
        "category": category.strip(),
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    with MEMORY_LOCK:
        memory = load_memory()
        memory.append(record)
        save_memory(memory)
    return {
        "status": "saved",
        "record": record
    }
def search_long_term_memory(query):
    if not isinstance(query, str) or not query.strip():
        return []
    query_words = set(query.casefold().split())
    with MEMORY_LOCK:
        memory = load_memory()
    results = []
    for item in memory:
        content = item.get("content", "")
        if not isinstance(content, str):
            continue
        content_words = set(content.casefold().split())
        if query_words.intersection(content_words):
            results.append(item)
    return results
def get_session_memory(session_id):
    session_id = validate_session_id(session_id)
    with MEMORY_LOCK:
        memory = load_memory()
    return [
        item
        for item in memory
        if item.get("session_id") == session_id
    ]
if __name__ == "__main__":
    print("LONG-TERM MEMORY")
    print("Memory storage configured.")
