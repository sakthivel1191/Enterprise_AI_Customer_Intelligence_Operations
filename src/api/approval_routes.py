
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel

from src.api.security import verify_api_key

from src.agent.approval_manager import (
    review_approval,
    get_pending_approvals,
    load_approvals
)

from src.agent.action_executor import execute_approved_action

from src.agent.audit_logger import log_approval


router = APIRouter(
    prefix="/agent",
    tags=["Agent Approval"],
    dependencies=[Depends(verify_api_key)]
)


class ApprovalRequest(BaseModel):

    approved: bool


@router.get("/approvals/pending")
def pending_approvals():

    return {
        "status": "success",
        "pending_approvals": get_pending_approvals()
    }


@router.post("/approve/{action_id}")
def approve_action(
    action_id: Annotated[
        str,
        Path(min_length=1, max_length=128)
    ],
    request: ApprovalRequest
):

    approvals = load_approvals()

    action_record = next(
        (
            item for item in approvals
            if item.get("action_id") == action_id
        ),
        None
    )

    if action_record is None:

        raise HTTPException(
            status_code=404,
            detail="Approval request not found."
        )

    approval_result = review_approval(
        action_id,
        request.approved
    )

    if "error" in approval_result:

        raise HTTPException(
            status_code=409,
            detail=approval_result["error"]
        )

    if not request.approved:

        log_approval(
            action_id,
            "rejected"
        )

        return {
            "message": "Action rejected successfully.",
            "action_id": action_id,
            "status": "rejected"
        }

    log_approval(
        action_id,
        "approved"
    )

    execution_result = execute_approved_action(
        action_record["payload"]
    )

    return {
        "message": "Approval decision recorded.",
        "action_id": action_id,
        "status": execution_result.get(
            "status",
            "execution_failed"
        ),
        "execution_result": execution_result
    }
