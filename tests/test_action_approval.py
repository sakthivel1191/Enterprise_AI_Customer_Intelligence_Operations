
from src.agent.action_executor import execute_approved_action


def test_unapproved_action_is_blocked():
    action = {
        "action_id": "unknown-test-action-999",
        "action": "send_email",
        "recipient": "test@example.com",
        "subject": "Test",
        "message": "Testing approval security"
    }

    result = execute_approved_action(action)

    assert result["status"] == "rejected"
    assert result["message"] == "Approval request not found."

    print("PASS: Unregistered action blocked")


def test_action_without_id_is_blocked():
    action = {
        "action": "send_email",
        "recipient": "test@example.com"
    }

    result = execute_approved_action(action)

    assert result["status"] == "rejected"
    assert result["message"] == "Action ID is missing."

    print("PASS: Action without ID blocked")


if __name__ == "__main__":
    test_unapproved_action_is_blocked()
    test_action_without_id_is_blocked()

    print("All approval security tests passed")
