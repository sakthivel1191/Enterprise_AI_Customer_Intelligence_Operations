import os
import logging
import joblib
import pandas as pd
from pathlib import Path
from src.ml.preprocessing import create_customer_features
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATHS = {
    "churn": PROJECT_ROOT / "artifacts" / "churn",
    "ticket": PROJECT_ROOT / "artifacts" / "ticket"
}
CHURN_MODEL_FILENAME = os.getenv(
    "CHURN_MODEL_FILENAME",
    "logistic_regression.joblib"
)
REQUIRED_CUSTOMER_FIELDS = {
    "age",
    "gender",
    "city",
    "tenure_months",
    "monthly_charges",
    "total_charges"
}
logger = logging.getLogger(__name__)
def validate_customer_data(customer_data):
    if not isinstance(customer_data, dict):
        return False, "Customer data must be a dictionary."
    missing_fields = (
        REQUIRED_CUSTOMER_FIELDS - set(customer_data)
    )
    if missing_fields:
        return False, {
            "error": "Missing customer fields.",
            "missing_fields": sorted(missing_fields)
        }
    for field in ["gender", "city"]:
        value = customer_data[field]
        if not isinstance(value, str) or not value.strip():
            return False, f"{field} must be valid text."
    numeric_fields = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges"
    ]
    for field in numeric_fields:
        try:
            value = float(customer_data[field])
        except (TypeError, ValueError):
            return False, f"{field} must be numeric."
        if not pd.notna(value) or value < 0:
            return False, f"{field} must be a non-negative number."
    if float(customer_data["age"]) <= 0:
        return False, "Age must be greater than zero."
    return True, None
def predict_churn(customer_data):
    valid, error = validate_customer_data(customer_data)
    if not valid:
        if isinstance(error, dict):
            return error
        return {"error": error}
    if not CHURN_MODEL_FILENAME.endswith(".joblib"):
        return {"error": "Invalid churn model filename."}
    model_path = (
        MODEL_PATHS["churn"] / CHURN_MODEL_FILENAME
    )
    if not model_path.is_file():
        return {
            "error": "Selected churn model not found.",
            "model": CHURN_MODEL_FILENAME
        }
    try:
        customer_df = pd.DataFrame([customer_data])
        customer_df = create_customer_features(customer_df)
        model = joblib.load(model_path)
        prediction = model.predict(customer_df)[0]
        probabilities = model.predict_proba(customer_df)[0]
        classes = list(model.classes_)
        if 1 not in classes:
            return {
                "error": "Churn model does not contain the positive class."
            }
        churn_probability = float(
            probabilities[classes.index(1)]
        )
        return {
            "prediction": (
                "Yes" if int(prediction) == 1 else "No"
            ),
            "churn_probability": round(
                churn_probability,
                4
            ),
            "model": model_path.name
        }
    except Exception:
        logger.exception("Churn prediction failed.")
        return {
            "error": "Unable to generate churn prediction."
        }
def validate_ticket_text(ticket_text):
    if not isinstance(ticket_text, str):
        return False
    if not ticket_text.strip():
        return False
    if len(ticket_text) > 5000:
        return False
    return True
def predict_ticket_category(ticket_text):
    if not validate_ticket_text(ticket_text):
        return {
            "error": "Ticket text must contain 1 to 5000 characters."
        }
    model_path = (
        MODEL_PATHS["ticket"] / "category_classifier.joblib"
    )
    if not model_path.is_file():
        return {
            "error": "Ticket category model not found."
        }
    try:
        model = joblib.load(model_path)
        prediction = model.predict([ticket_text.strip()])
        return {
            "category": str(prediction[0])
        }
    except Exception:
        logger.exception("Ticket category prediction failed.")
        return {
            "error": "Unable to predict ticket category."
        }
def predict_ticket_priority(ticket_text):
    if not validate_ticket_text(ticket_text):
        return {
            "error": "Ticket text must contain 1 to 5000 characters."
        }
    model_path = (
        MODEL_PATHS["ticket"] / "priority_classifier.joblib"
    )
    if not model_path.is_file():
        return {
            "error": "Ticket priority model not found."
        }
    try:
        model = joblib.load(model_path)
        prediction = model.predict([ticket_text.strip()])
        return {
            "priority": str(prediction[0])
        }
    except Exception:
        logger.exception("Ticket priority prediction failed.")
        return {
            "error": "Unable to predict ticket priority."
        }
if __name__ == "__main__":
    print("PREDICTION TOOL CONFIGURED")
    print("Churn model:", CHURN_MODEL_FILENAME)
    print("Ticket category model configured")
    print("Ticket priority model configured")
