import json
import os
import threading
from pathlib import Path
from datetime import datetime
APPROVAL_FILE = Path("data/processed/pending_approvals.json")
APPROVAL_LOCK = threading.RLock()
def load_approvals():
    with APPROVAL_LOCK:
        if not APPROVAL_FILE.exists():
            return []
        with open(APPROVAL_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
def save_approvals(approvals):
    with APPROVAL_LOCK:
        APPROVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        temp_file = APPROVAL_FILE.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as file:
            json.dump(
                approvals,
                file,
                indent=4,
                ensure_ascii=False
            )
        os.replace(temp_file, APPROVAL_FILE)
def request_approval(action):
    if action.get("action") not in {"send_email", "update_crm"}:
        return {"error": "Unsupported approval action."}
    if not action.get("action_id"):
        return {"error": "Action ID is missing."}
    with APPROVAL_LOCK:
        approvals = load_approvals()
        existing = next(
            (
                item for item in approvals
                if item.get("action_id") == action["action_id"]
            ),
            None
        )
        if existing:
            if existing.get("payload") != action:
                return {
                    "error": "Action ID already belongs to a different payload."
                }
            return {
                "status": existing["status"],
                "action_id": existing["action_id"]
            }
        record = {
            "action_id": action["action_id"],
            "action": action["action"],
            "payload": action,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
            "reviewed_at": None,
            "execution_started_at": None,
            "execution_finished_at": None,
            "execution_result": None
        }
        approvals.append(record)
        save_approvals(approvals)
        return {
            "status": "pending",
            "action_id": action["action_id"],
            "message": "Human approval required."
        }
def review_approval(action_id, approved):
    if not isinstance(approved, bool):
        return {"error": "Approval decision must be true or false."}
    with APPROVAL_LOCK:
        approvals = load_approvals()
        for item in approvals:
            if item.get("action_id") == action_id:
                if item.get("status") != "pending":
                    return {
                        "error": "This action has already been reviewed."
                    }
                item["status"] = "approved" if approved else "rejected"
                item["reviewed_at"] = datetime.now().isoformat()
                save_approvals(approvals)
                return {
                    "action_id": action_id,
                    "status": item["status"]
                }
        return {"error": "Approval request not found."}
def claim_approval_for_execution(action):
    action_id = action.get("action_id")
    if not action_id:
        return {"error": "Action ID is missing."}
    with APPROVAL_LOCK:
        approvals = load_approvals()
        for item in approvals:
            if item.get("action_id") == action_id:
                if item.get("status") != "approved":
                    return {
                        "error": "Action is not approved or has already been claimed.",
                        "status": item.get("status")
                    }
                if item.get("payload") != action:
                    return {
                        "error": "Action payload does not match approval record."
                    }
                item["status"] = "executing"
                item["execution_started_at"] = datetime.now().isoformat()
                save_approvals(approvals)
                return {
                    "status": "executing",
                    "action_id": action_id,
                    "payload": item["payload"]
                }
        return {"error": "Approval request not found."}
def finish_approval_execution(action_id, success, result):
    with APPROVAL_LOCK:
        approvals = load_approvals()
        for item in approvals:
            if item.get("action_id") == action_id:
                if item.get("status") != "executing":
                    return {
                        "error": "Action is not currently executing."
                    }
                item["status"] = (
                    "executed" if success else "execution_failed"
                )
                item["execution_finished_at"] = datetime.now().isoformat()
                item["execution_result"] = result
                save_approvals(approvals)
                return {
                    "action_id": action_id,
                    "status": item["status"]
                }
        return {"error": "Approval request not found."}
def get_pending_approvals():
    return [
        item for item in load_approvals()
        if item.get("status") == "pending"
    ]
if __name__ == "__main__":
    print("APPROVAL MANAGER")
    print("Approval workflow configured.")
