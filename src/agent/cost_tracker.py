import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
COST_FILE = Path("reports/agent/token_usage.json")
USAGE_LOCK = threading.RLock()
def validate_number(value, field_name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number.")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be finite and non-negative.")
    return value
def validate_token_count(value, field_name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer.")
    if value < 0:
        raise ValueError(f"{field_name} cannot be negative.")
    return value
def validate_session_id(session_id):
    if session_id is not None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("Session ID must be a non-empty string.")
        if len(session_id) > 64:
            raise ValueError("Session ID is too long.")
    return session_id
def load_usage():
    if not COST_FILE.exists():
        return []
    try:
        with COST_FILE.open("r", encoding="utf-8") as file:
            records = json.load(file)
        if not isinstance(records, list):
            raise ValueError("Usage data must be a JSON list.")
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Usage records must be dictionaries.")
            required_fields = {
                "model",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "estimated_cost"
            }
            if not required_fields.issubset(record):
                raise ValueError("Usage record is missing required fields.")
        return records
    except (json.JSONDecodeError, OSError, ValueError) as error:
        raise RuntimeError(
            "Unable to read valid usage records."
        ) from error
def save_usage(records):
    if not isinstance(records, list):
        raise ValueError("Usage records must be a list.")
    COST_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    temporary_file = COST_FILE.with_name(
        COST_FILE.name + ".tmp"
    )
    try:
        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                records,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )
            file.flush()
        temporary_file.replace(COST_FILE)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()
def record_usage(
    model,
    prompt_tokens,
    completion_tokens,
    input_price_per_million=0.0,
    output_price_per_million=0.0,
    session_id=None
):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Model name is required.")
    model = model.strip()
    validate_session_id(session_id)
    prompt_tokens = validate_token_count(
        prompt_tokens,
        "Prompt tokens"
    )
    completion_tokens = validate_token_count(
        completion_tokens,
        "Completion tokens"
    )
    input_price_per_million = validate_number(
        input_price_per_million,
        "Input price"
    )
    output_price_per_million = validate_number(
        output_price_per_million,
        "Output price"
    )
    input_cost = (
        prompt_tokens / 1_000_000
    ) * input_price_per_million
    output_cost = (
        completion_tokens / 1_000_000
    ) * output_price_per_million
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "input_cost": round(input_cost, 8),
        "output_cost": round(output_cost, 8),
        "estimated_cost": round(input_cost + output_cost, 8)
    }
    with USAGE_LOCK:
        records = load_usage()
        records.append(record)
        save_usage(records)
    return record
def get_usage_summary(session_id=None):
    validate_session_id(session_id)
    with USAGE_LOCK:
        records = load_usage()
    if session_id is not None:
        records = [
            item
            for item in records
            if item.get("session_id") == session_id
        ]
    return {
        "total_requests": len(records),
        "total_prompt_tokens": sum(
            item["prompt_tokens"] for item in records
        ),
        "total_completion_tokens": sum(
            item["completion_tokens"] for item in records
        ),
        "total_tokens": sum(
            item["total_tokens"] for item in records
        ),
        "estimated_cost": round(
            sum(item["estimated_cost"] for item in records),
            8
        )
    }
def get_model_usage_summary():
    with USAGE_LOCK:
        records = load_usage()
    summary = {}
    for item in records:
        model = item["model"]
        if model not in summary:
            summary[model] = {
                "requests": 0,
                "total_tokens": 0,
                "estimated_cost": 0.0
            }
        summary[model]["requests"] += 1
        summary[model]["total_tokens"] += item["total_tokens"]
        summary[model]["estimated_cost"] += item["estimated_cost"]
    for model in summary:
        summary[model]["estimated_cost"] = round(
            summary[model]["estimated_cost"],
            8
        )
    return summary
if __name__ == "__main__":
    print("AGENT COST TRACKER")
    print("Usage tracking configured.")
