import re
import uuid
import logging
from datetime import datetime, timezone
logger = logging.getLogger(__name__)
EMAIL_PATTERN = re.compile(
    r"^[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?(?:\.[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?)+$",
    re.IGNORECASE
)
MAX_RECIPIENT_LENGTH = 254
MAX_SUBJECT_LENGTH = 200
MAX_MESSAGE_LENGTH = 10000
def create_email_draft(to, subject, message):
    if not isinstance(to, str):
        return {"error": "A valid email address is required"}
    recipient = to.strip()
    if (
        not recipient
        or len(recipient) > MAX_RECIPIENT_LENGTH
        or not EMAIL_PATTERN.fullmatch(recipient)
    ):
        return {"error": "A valid email address is required"}
    if not isinstance(subject, str) or not subject.strip():
        return {"error": "Subject cannot be empty"}
    if not isinstance(message, str) or not message.strip():
        return {"error": "Message cannot be empty"}
    subject = subject.strip()
    message = message.strip()
    if len(subject) > MAX_SUBJECT_LENGTH:
        return {"error": "Subject exceeds the character limit"}
    if len(message) > MAX_MESSAGE_LENGTH:
        return {"error": "Message exceeds the character limit"}
    return {
        "action_id": str(uuid.uuid4()),
        "status": "pending_approval",
        "recipient": recipient,
        "subject": subject,
        "message": message,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "action": "send_email"
    }
def send_email(draft, approved=False):
    if approved is not True:
        return {
            "status": "approval_required",
            "message": "Email cannot be sent without human approval."
        }
    if not isinstance(draft, dict):
        return {"error": "Invalid email draft"}
    if draft.get("action") != "send_email":
        return {"error": "Invalid email draft"}
    recipient = draft.get("recipient")
    subject = draft.get("subject")
    message = draft.get("message")
    if not isinstance(recipient, str) or not EMAIL_PATTERN.fullmatch(recipient):
        return {"error": "Invalid email recipient"}
    if (
        not isinstance(subject, str)
        or not subject.strip()
        or len(subject) > MAX_SUBJECT_LENGTH
    ):
        return {"error": "Invalid email subject"}
    if (
        not isinstance(message, str)
        or not message.strip()
        or len(message) > MAX_MESSAGE_LENGTH
    ):
        return {"error": "Invalid email message"}
    if draft.get("status") != "pending_approval":
        return {"error": "Email draft is not pending approval"}
    if not isinstance(draft.get("action_id"), str):
        return {"error": "Invalid email action ID"}
    return {
        "status": "simulated_sent",
        "recipient": recipient,
        "subject": subject,
        "message": "Email sending simulated successfully."
    }
if __name__ == "__main__":
    draft = create_email_draft(
        "customer@example.com",
        "Customer Support Follow-up",
        "We are following up on your support request."
    )
    print("EMAIL DRAFT")
    print(draft)
    print("\nSEND WITHOUT APPROVAL")
    print(send_email(draft))
