from src.database.crud import get_conversation_messages
from src.agent.conversation_summary import (
    save_conversation_summary,
    get_conversation_summary
)
MAX_RECENT_MESSAGES = 10
SUMMARY_AFTER_MESSAGES = 20
def build_conversation_context(db, session_id):
    messages = get_conversation_messages(
        db,
        session_id
    )
    saved_summary = get_conversation_summary(session_id)
    previous_summary = (
        saved_summary.get("summary", "")
        if saved_summary
        else ""
    )
    summarized_count = (
        saved_summary.get("summarized_message_count", 0)
        if saved_summary
        else 0
    )
    summarized_count = max(
        0,
        min(summarized_count, len(messages))
    )
    if not messages:
        return {
            "summary": previous_summary,
            "recent_messages": []
        }
    recent_messages = messages[-MAX_RECENT_MESSAGES:]
    if len(messages) > SUMMARY_AFTER_MESSAGES:
        summary_end = len(messages) - MAX_RECENT_MESSAGES
        if summary_end > summarized_count:
            new_messages = messages[summarized_count:summary_end]
            if new_messages:
                saved_summary = save_conversation_summary(
                    session_id,
                    new_messages,
                    summarized_message_count=summary_end
                )
                previous_summary = saved_summary["summary"]
    return {
        "summary": previous_summary,
        "recent_messages": recent_messages
    }
def format_context_for_agent(context):
    summary = context.get("summary", "")
    recent_messages = context.get("recent_messages", [])
    formatted_context = []
    if summary:
        formatted_context.append(
            "Previous conversation summary:\n" + summary
        )
    if recent_messages:
        formatted_context.append(
            "Recent conversation:\n"
            + "\n".join(
                f"{message.get('role', 'unknown')}: "
                f"{message.get('content', '')}"
                for message in recent_messages
            )
        )
    return "\n\n".join(formatted_context)
if __name__ == "__main__":
    print("CONVERSATION CONTEXT MANAGER")
    print("Recent messages:", MAX_RECENT_MESSAGES)
    print("Summary threshold:", SUMMARY_AFTER_MESSAGES)
