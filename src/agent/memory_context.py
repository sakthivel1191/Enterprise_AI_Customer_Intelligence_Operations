import logging
import threading
from src.agent.memory import AgentMemory
from src.agent.long_term_memory import (
    add_long_term_memory,
    search_long_term_memory
)
from src.agent.long_term_memory import (
        get_session_memory as get_long_term_session_memory
    )
logger = logging.getLogger(__name__)
SESSION_MEMORIES = {}
SESSION_MEMORY_LOCK = threading.RLock()
def validate_session_id(session_id):
    if not isinstance(session_id, str):
        raise ValueError("Session ID must be a string.")
    session_id = session_id.strip()
    if not session_id or len(session_id) > 64:
        raise ValueError("Invalid session ID.")
    return session_id
def get_session_memory(session_id):
    session_id = validate_session_id(session_id)
    with SESSION_MEMORY_LOCK:
        if session_id not in SESSION_MEMORIES:
            SESSION_MEMORIES[session_id] = AgentMemory(
                max_messages=10
            )
        return SESSION_MEMORIES[session_id]
def get_vector_memory_functions():
    from src.agent.vector_memory import (
        save_memory,
        search_memories
    )
    return save_memory, search_memories
def add_message_to_memory(session_id, role, content):
    session_id = validate_session_id(session_id)
    if role not in {"user", "assistant"}:
        raise ValueError("Invalid message role.")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content must be a non-empty string.")
    memory = get_session_memory(session_id)
    memory.add_message(
        session_id,
        role,
        content
    )
    if role == "assistant":
        try:
            add_long_term_memory(
                session_id,
                content
            )
        except Exception:
            logger.exception(
                "Unable to save keyword memory."
            )
        try:
            save_memory, _ = get_vector_memory_functions()
            save_memory(
                content,
                session_id
            )
        except Exception:
            logger.exception(
                "Unable to save vector memory."
            )
def get_memory_context(session_id, query):
    session_id = validate_session_id(session_id)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    memory = get_session_memory(session_id)
    recent_messages = memory.get_history(session_id)
    keyword_memories = []
    semantic_memories = []
    try:
        keyword_results = search_long_term_memory(query)
        if isinstance(keyword_results, list):
            keyword_memories = [
                item
                for item in keyword_results
                if isinstance(item, dict)
                and item.get("session_id") == session_id
            ]
    except Exception:
        logger.exception(
            "Keyword memory search failed."
        )
    try:
        _, search_memories = get_vector_memory_functions()
        results = search_memories(
            query,
            top_k=3,
            session_id=session_id
        )
        if isinstance(results, list):
            semantic_memories = results
    except Exception:
        logger.exception(
            "Semantic memory search failed."
        )
    return {
        "recent_messages": recent_messages,
        "keyword_memories": keyword_memories,
        "semantic_memories": semantic_memories
    }
def get_all_session_memories(session_id):
    session_id = validate_session_id(session_id)
    return get_long_term_session_memory(session_id)
def clear_session_memory(session_id):
    session_id = validate_session_id(session_id)
    with SESSION_MEMORY_LOCK:
        memory = SESSION_MEMORIES.get(session_id)
    if memory is not None:
        memory.clear_history(session_id)
if __name__ == "__main__":
    print("AGENT MEMORY CONTEXT")
    print("Short-term memory: Configured")
    print("Keyword memory: Configured")
    print("Semantic memory: Configured")
