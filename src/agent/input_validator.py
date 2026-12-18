import re
def validate_user_message(message):
    if not isinstance(message, str):
        return False, "Message must be text."
    message = message.strip()
    if not message:
        return False, "Message cannot be empty."
    if len(message) > 5000:
        return False, "Message cannot exceed 5000 characters."
    return True, message
def validate_session_id(session_id):
    if not isinstance(session_id, str):
        return False, "Session ID must be text."
    session_id = session_id.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", session_id):
        return False, "Invalid session ID."
    return True, session_id
if __name__ == "__main__":
    print("INPUT VALIDATION TEST")
    print(validate_user_message("What is our total sales revenue?"))
    print(validate_session_id("session-001"))
    print(validate_user_message(""))
