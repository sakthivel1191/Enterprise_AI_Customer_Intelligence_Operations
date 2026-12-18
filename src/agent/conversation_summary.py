import json
from datetime import datetime
from pathlib import Path
SUMMARY_FILE = Path("data/processed/conversation_summaries.json")
def load_summaries():
    if not SUMMARY_FILE.exists():
        return {}
    with open(SUMMARY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)
def save_summaries(summaries):
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(
            summaries,
            file,
            indent=4,
            ensure_ascii=False
        )
def create_conversation_summary(messages):
    if not messages:
        return ""
    summary_parts = []
    for message in messages:
        role = message.get("role", "unknown")
        content = message.get("content", "")
        if content:
            summary_parts.append(
                f"{role}: {content}"
            )
    return "\n".join(summary_parts)
def save_conversation_summary(
    session_id,
    messages,
    summarized_message_count=None
):
    summaries = load_summaries()
    existing = summaries.get(session_id, {})
    previous_summary = existing.get("summary", "")
    new_summary = create_conversation_summary(messages)
    if previous_summary and new_summary:
        combined_summary = (
            previous_summary
            + "\n"
            + new_summary
        )
    elif new_summary:
        combined_summary = new_summary
    else:
        combined_summary = previous_summary
    previous_count = existing.get(
        "summarized_message_count",
        existing.get("message_count", 0)
    )
    if summarized_message_count is None:
        summarized_message_count = previous_count + len(messages)
    summaries[session_id] = {
        "summary": combined_summary,
        "message_count": summarized_message_count,
        "summarized_message_count": summarized_message_count,
        "updated_at": datetime.now().isoformat()
    }
    save_summaries(summaries)
    return summaries[session_id]
def get_conversation_summary(session_id):
    summaries = load_summaries()
    return summaries.get(session_id)
def delete_conversation_summary(session_id):
    summaries = load_summaries()
    if session_id not in summaries:
        return {
            "status": "not_found"
        }
    del summaries[session_id]
    save_summaries(summaries)
    return {
        "status": "deleted",
        "session_id": session_id
    }
if __name__ == "__main__":
    print("CONVERSATION SUMMARY")
    print("Summary storage configured.")
