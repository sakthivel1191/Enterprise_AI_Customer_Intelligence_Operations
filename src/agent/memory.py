import threading
from collections import deque
class AgentMemory:
    def __init__(self, max_messages=10):
        if (
            isinstance(max_messages, bool)
            or not isinstance(max_messages, int)
            or max_messages < 1
        ):
            raise ValueError(
                "max_messages must be a positive integer."
            )
        self.max_messages = max_messages
        self.conversations = {}
        self._lock = threading.RLock()
    def validate_session_id(self, session_id):
        if not isinstance(session_id, str):
            raise ValueError("Session ID must be a string.")
        session_id = session_id.strip()
        if not session_id or len(session_id) > 64:
            raise ValueError("Invalid session ID.")
        return session_id
    def add_message(self, session_id, role, content):
        session_id = self.validate_session_id(session_id)
        if role not in {"user", "assistant", "system", "tool"}:
            raise ValueError("Invalid message role.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must be non-empty.")
        message = {
            "role": role,
            "content": content
        }
        with self._lock:
            if session_id not in self.conversations:
                self.conversations[session_id] = deque(
                    maxlen=self.max_messages
                )
            self.conversations[session_id].append(message)
    def get_history(self, session_id):
        session_id = self.validate_session_id(session_id)
        with self._lock:
            if session_id not in self.conversations:
                return []
            return [
                message.copy()
                for message in self.conversations[session_id]
            ]
    def clear_history(self, session_id):
        session_id = self.validate_session_id(session_id)
        with self._lock:
            self.conversations.pop(session_id, None)
    def get_message_count(self, session_id):
        session_id = self.validate_session_id(session_id)
        with self._lock:
            if session_id not in self.conversations:
                return 0
            return len(self.conversations[session_id])
if __name__ == "__main__":
    memory = AgentMemory(max_messages=5)
    memory.add_message(
        "user-1",
        "user",
        "What is our total revenue?"
    )
    memory.add_message(
        "user-1",
        "assistant",
        "Our total revenue is 579500."
    )
    memory.add_message(
        "user-1",
        "user",
        "How many sales do we have?"
    )
    print("CONVERSATION HISTORY")
    print(memory.get_history("user-1"))
    print("\nMESSAGE COUNT")
    print(memory.get_message_count("user-1"))
    print("\nCLEAR MEMORY")
    memory.clear_history("user-1")
    print(memory.get_history("user-1"))
