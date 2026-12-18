import logging
import random
import time
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    APIStatusError
)
logger = logging.getLogger(__name__)
DEFAULT_MAX_RETRIES = 3
DEFAULT_INITIAL_DELAY = 2
MAX_DELAY = 30
RETRYABLE_STATUS_CODES = {
    408,
    409,
    429,
    500,
    502,
    503,
    504
}
def is_retryable_error(error):
    if isinstance(
        error,
        (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError
        )
    ):
        return True
    if isinstance(error, APIStatusError):
        return error.status_code in RETRYABLE_STATUS_CODES
    return False
def execute_with_retry(
    function,
    *args,
    max_retries=DEFAULT_MAX_RETRIES,
    initial_delay=DEFAULT_INITIAL_DELAY,
    **kwargs
):
    if not callable(function):
        raise ValueError("Function must be callable.")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise ValueError("Maximum retries must be an integer.")
    if max_retries < 0 or max_retries > 10:
        raise ValueError("Maximum retries must be between 0 and 10.")
    if isinstance(initial_delay, bool) or not isinstance(initial_delay, (int, float)):
        raise ValueError("Initial delay must be a number.")
    if initial_delay < 0:
        raise ValueError("Initial delay cannot be negative.")
    if not isinstance(initial_delay, (int, float)) or not float(initial_delay) < float("inf"):
        raise ValueError("Initial delay must be finite.")
    delay = min(initial_delay, MAX_DELAY)
    for attempt in range(max_retries + 1):
        try:
            result = function(*args, **kwargs)
            return {
                "status": "success",
                "attempts": attempt + 1,
                "result": result
            }
        except Exception as error:
            retryable = is_retryable_error(error)
            logger.warning(
                "Operation attempt %s failed. Error type: %s. Retryable: %s",
                attempt + 1,
                type(error).__name__,
                retryable
            )
            if not retryable or attempt == max_retries:
                return {
                    "status": "failed",
                    "attempts": attempt + 1,
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "retryable": retryable
                }
            wait_time = min(
                delay + random.uniform(0, delay * 0.25),
                MAX_DELAY
            )
            time.sleep(wait_time)
            delay = min(
                max(delay * 2, 1),
                MAX_DELAY
            )
    return {
        "status": "failed",
        "attempts": max_retries + 1,
        "error": "Maximum retry attempts exceeded.",
        "error_type": "RetryLimitExceeded",
        "retryable": True
    }
def is_retry_successful(result):
    return (
        isinstance(result, dict)
        and result.get("status") == "success"
    )
if __name__ == "__main__":
    def sample_operation():
        return {
            "message": "Operation completed"
        }
    result = execute_with_retry(
        sample_operation
    )
    print("ERROR RECOVERY")
    print(result)
