from src.agent.config import MAX_ITERATIONS, AGENT_MODEL, AGENT_SYSTEM_PROMPT
def validate_agent_config():
    errors = []
    if (
        isinstance(MAX_ITERATIONS, bool)
        or not isinstance(MAX_ITERATIONS, int)
        or MAX_ITERATIONS < 1
    ):
        errors.append("MAX_ITERATIONS must be a positive integer")
    elif MAX_ITERATIONS > 15:
        errors.append("MAX_ITERATIONS cannot exceed 15")
    if not isinstance(AGENT_MODEL, str) or not AGENT_MODEL.strip():
        errors.append("AGENT_MODEL must be a non-empty string")
    if not isinstance(AGENT_SYSTEM_PROMPT, str) or not AGENT_SYSTEM_PROMPT.strip():
        errors.append("AGENT_SYSTEM_PROMPT must be a non-empty string")
    return {
        "valid": not errors,
        "errors": errors
    }
if __name__ == "__main__":
    result = validate_agent_config()
    print("AGENT CONFIGURATION VALIDATION")
    print("Valid:", result["valid"])
    for error in result["errors"]:
        print("Error:", error)
    if result["valid"]:
        print("Agent configuration is valid")
