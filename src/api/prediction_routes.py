
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.api.security import verify_api_key

from src.agent.prediction_tool import (
    predict_churn,
    predict_ticket_category,
    predict_ticket_priority
)


router = APIRouter(
    prefix="/predict",
    tags=["ML Predictions"]
)


class TicketRequest(BaseModel):
    ticket_text: str = Field(
        min_length=3,
        max_length=2000
    )

    @field_validator("ticket_text")
    @classmethod
    def validate_ticket_text(cls, value):
        value = value.strip()

        if len(value) < 3:
            raise ValueError("Ticket text must contain at least 3 characters.")

        return value


class CustomerRequest(BaseModel):
    customer_data: dict[str, Any] = Field(
        min_length=1
    )


def handle_prediction_error(result):
    if not isinstance(result, dict):
        raise HTTPException(
            status_code=500,
            detail="Prediction returned an invalid response."
        )

    error = result.get("error", "Prediction failed")

    if not isinstance(error, str):
        error = "Prediction failed"

    if "missing customer fields" in error.lower():
        raise HTTPException(
            status_code=400,
            detail={
                "message": error,
                "missing_fields": result.get("missing_fields", [])
            }
        )

    if "model not found" in error.lower():
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable."
        )

    raise HTTPException(
        status_code=500,
        detail="Prediction could not be completed."
    )


def run_prediction(prediction_function, *args):
    try:
        result = prediction_function(*args)

        if not isinstance(result, dict):
            raise HTTPException(
                status_code=500,
                detail="Prediction returned an invalid response."
            )

        if "error" in result:
            handle_prediction_error(result)

        return result

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed."
        )


@router.post("/ticket/category")
def ticket_category(
    request: TicketRequest,
    authenticated: bool = Depends(verify_api_key)
):
    result = run_prediction(
        predict_ticket_category,
        request.ticket_text
    )

    return {
        "status": "success",
        "prediction_type": "ticket_category",
        "result": result
    }


@router.post("/ticket/priority")
def ticket_priority(
    request: TicketRequest,
    authenticated: bool = Depends(verify_api_key)
):
    result = run_prediction(
        predict_ticket_priority,
        request.ticket_text
    )

    return {
        "status": "success",
        "prediction_type": "ticket_priority",
        "result": result
    }


@router.post("/churn")
def churn_prediction(
    request: CustomerRequest,
    authenticated: bool = Depends(verify_api_key)
):
    result = run_prediction(
        predict_churn,
        request.customer_data
    )

    return {
        "status": "success",
        "prediction_type": "customer_churn",
        "result": result
    }
