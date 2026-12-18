import json
import logging
import math
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CRM_FILE = PROJECT_ROOT / "data" / "processed" / "crm_records.json"
CUSTOMERS_FILE = PROJECT_ROOT / "data" / "raw" / "customers.csv"
logger = logging.getLogger(__name__)
ALLOWED_FIELDS = {
    "city",
    "monthly_charges",
    "total_charges",
    "churn"
}
def load_crm_records():
    if not CRM_FILE.exists():
        return []
    try:
        with open(CRM_FILE, "r", encoding="utf-8") as file:
            records = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Unable to read CRM records.") from error
    if not isinstance(records, list):
        raise ValueError("CRM records must contain a JSON list.")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("CRM records contain invalid entries.")
    return records
def validate_updates(updates):
    if not isinstance(updates, dict) or not updates:
        raise ValueError("Updates must be a non-empty dictionary.")
    invalid_fields = set(updates) - ALLOWED_FIELDS
    if invalid_fields:
        raise ValueError("Updates contain unsupported fields.")
    validated = {}
    for field, value in updates.items():
        if field == "city":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("City must be a non-empty string.")
            validated[field] = value.strip()
        elif field in {"monthly_charges", "total_charges"}:
            if isinstance(value, bool):
                raise ValueError(f"{field} must be a valid number.")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{field} must be a valid number.")
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{field} must be finite and non-negative.")
            validated[field] = number
        elif field == "churn":
            if not isinstance(value, str) or value.strip().lower() not in {
                "yes", "no"
            }:
                raise ValueError("Churn must be Yes or No.")
            validated[field] = value.strip().capitalize()
    return validated
def prepare_crm_update(customer_id, updates):
    if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id < 1:
        return {"error": "Invalid customer ID"}
    try:
        validated_updates = validate_updates(updates)
        records = load_crm_records()
        if not records and CUSTOMERS_FILE.exists():
            customers = pd.read_csv(CUSTOMERS_FILE)
            if "customer_id" not in customers.columns:
                return {"error": "Customer dataset is missing customer IDs."}
            records = customers.to_dict(orient="records")
        customer_exists = any(
            str(record.get("customer_id", "")).strip() == str(customer_id)
            for record in records
        )
        if not customer_exists:
            return {"error": "Customer not found"}
        return {
            "action_id": str(uuid.uuid4()),
            "action": "update_crm",
            "status": "pending_approval",
            "customer_id": customer_id,
            "updates": validated_updates,
            "created_at": datetime.now(timezone.utc).isoformat()
        }
    except (ValueError, OSError) as error:
        logger.warning("CRM update preparation failed: %s", type(error).__name__)
        return {"error": "Unable to prepare CRM update."}
def save_crm_records(records):
    CRM_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=CRM_FILE.parent,
            suffix=".tmp",
            delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump(records, file, indent=4, ensure_ascii=False, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, CRM_FILE)
    except (OSError, TypeError, ValueError):
        if temporary_path and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)
        raise
def update_crm_record(action, approved=False):
    if approved is not True:
        return {
            "status": "approval_required",
            "message": "CRM update requires human approval."
        }
    if not isinstance(action, dict):
        return {"error": "Invalid CRM action"}
    if action.get("action") != "update_crm":
        return {"error": "Invalid CRM action"}
    customer_id = action.get("customer_id")
    if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id < 1:
        return {"error": "Invalid customer ID"}
    try:
        updates = validate_updates(action.get("updates"))
        records = load_crm_records()
        if not records:
            if not CUSTOMERS_FILE.exists():
                return {"error": "Customer records are unavailable."}
            customers = pd.read_csv(CUSTOMERS_FILE)
            if "customer_id" not in customers.columns:
                return {"error": "Customer dataset is missing customer IDs."}
            records = customers.to_dict(orient="records")
        matching_records = [
            record for record in records
            if str(record.get("customer_id", "")).strip() == str(customer_id)
        ]
        if not matching_records:
            return {"error": "Customer not found"}
        if len(matching_records) > 1:
            return {"error": "Duplicate customer records found."}
        matching_records[0].update(updates)
        save_crm_records(records)
        return {
            "status": "success",
            "customer_id": customer_id,
            "message": "CRM record updated successfully."
        }
    except Exception as error:
        logger.exception("CRM update failed: %s", type(error).__name__)
        return {"error": "Unable to update CRM record."}
if __name__ == "__main__":
    draft = prepare_crm_update(1, {"city": "Chennai"})
    print("CRM UPDATE DRAFT")
    print(draft)
    print("\nWITHOUT APPROVAL")
    print(update_crm_record(draft))
