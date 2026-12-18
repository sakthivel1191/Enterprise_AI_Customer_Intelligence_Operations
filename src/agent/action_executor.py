from src.agent.approval_manager import (
    request_approval,
    claim_approval_for_execution,
    finish_approval_execution
)
from src.agent.email_tool import send_email
from src.agent.crm_tool import update_crm_record
from src.agent.audit_logger import log_approval
def submit_action_for_approval(action):
    action_type = action.get("action")
    if action_type not in ["send_email", "update_crm"]:
        return {
            "status": "rejected",
            "message": "This action is not supported."
        }
    if not action.get("action_id"):
        return {
            "status": "rejected",
            "message": "Action ID is missing."
        }
    approval_request = request_approval(action)
    if "error" in approval_request:
        return {
            "status": "error",
            "message": approval_request["error"]
        }
    return {
        "status": approval_request.get("status", "error"),
        "action_id": action["action_id"],
        "approval": approval_request
    }
def execute_approved_action(action):
    action_id = action.get("action_id")
    if not action_id:
        return {
            "status": "rejected",
            "message": "Action ID is missing."
        }
    claim = claim_approval_for_execution(action)
    if "error" in claim:
        return {
            "status": "rejected",
            "message": claim["error"],
            "approval_status": claim.get("status")
        }
    approved_action = claim["payload"]
    action_type = approved_action.get("action")
    try:
        if action_type == "send_email":
            result = send_email(
                approved_action,
                approved=True
            )
        elif action_type == "update_crm":
            result = update_crm_record(
                approved_action,
                approved=True
            )
        else:
            result = {
                "status": "rejected",
                "message": "Unsupported action."
            }
            finish_approval_execution(
                action_id,
                False,
                result
            )
            return result
        success = (
            isinstance(result, dict)
            and result.get("status") in {
                "success",
                "simulated_sent"
            }
        )
        final_status = finish_approval_execution(
            action_id,
            success,
            result
        )
        log_approval(
            action_id,
            final_status.get("status", "execution_failed")
        )
        return {
            "status": final_status.get(
                "status",
                "execution_failed"
            ),
            "action_id": action_id,
            "result": result
        }
    except Exception as error:
        failure_result = {
            "status": "execution_failed",
            "message": str(error)
        }
        finish_approval_execution(
            action_id,
            False,
            failure_result
        )
        log_approval(
            action_id,
            "execution_failed",
            details={"error": str(error)}
        )
        return failure_result
if __name__ == "__main__":
    print("SECURE ACTION EXECUTOR")
    print("Approval and execution states configured.")
        