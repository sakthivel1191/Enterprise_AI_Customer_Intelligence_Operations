
import json
from functools import lru_cache

import tiktoken


MODEL_ENCODING = "cl100k_base"
DEFAULT_MAX_TOKENS = 6000


@lru_cache(maxsize=1)
def get_encoding():

    return tiktoken.get_encoding(MODEL_ENCODING)


def count_tokens(text):

    if not isinstance(text, str):

        text = json.dumps(
            text,
            ensure_ascii=False,
            default=str
        )

    return len(
        get_encoding().encode(text)
    )


def validate_messages(messages):

    if not isinstance(messages, list):
        raise ValueError("Messages must be a list.")

    for message in messages:

        if not isinstance(message, dict):
            raise ValueError("Each message must be a dictionary.")

        if not isinstance(message.get("role"), str):
            raise ValueError("Each message must have a valid role.")

    return messages


def validate_token_limit(max_tokens):

    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise ValueError("Maximum tokens must be an integer.")

    if max_tokens <= 0:
        raise ValueError("Maximum tokens must be greater than zero.")

    return max_tokens


def count_message_tokens(messages):

    validate_messages(messages)

    total_tokens = 0

    for message in messages:

        total_tokens += 4

        total_tokens += count_tokens(
            message.get("role", "")
        )

        total_tokens += count_tokens(
            message.get("content", "") or ""
        )

        for field in (
            "name",
            "tool_calls",
            "tool_call_id",
            "function_call"
        ):

            if message.get(field):
                total_tokens += count_tokens(
                    message[field]
                )

    return total_tokens + 2


def check_token_limit(
    messages,
    max_tokens=DEFAULT_MAX_TOKENS
):

    max_tokens = validate_token_limit(max_tokens)

    total_tokens = count_message_tokens(messages)

    return {
        "total_tokens": total_tokens,
        "maximum_tokens": max_tokens,
        "remaining_tokens": max(
            0,
            max_tokens - total_tokens
        ),
        "within_limit": total_tokens <= max_tokens
    }


def trim_messages(
    messages,
    max_tokens=DEFAULT_MAX_TOKENS
):

    max_tokens = validate_token_limit(max_tokens)

    validate_messages(messages)

    if not messages:
        return []

    system_messages = [
        message
        for message in messages
        if message.get("role") == "system"
    ]

    conversation_messages = [
        message
        for message in messages
        if message.get("role") != "system"
    ]

    system_tokens = count_message_tokens(
        system_messages
    )

    if system_tokens > max_tokens:
        raise ValueError(
            "System messages exceed the maximum token limit."
        )

    selected_messages = []

    for message in reversed(conversation_messages):

        candidate = (
            system_messages
            + [message]
            + selected_messages
        )

        if count_message_tokens(candidate) <= max_tokens:

            selected_messages.insert(
                0,
                message
            )

        else:
            if not selected_messages:
                raise ValueError(
                    "A conversation message exceeds the available token limit."
                )

            break

    return system_messages + selected_messages


if __name__ == "__main__":

    sample_messages = [
        {
            "role": "user",
            "content": "What is our total sales revenue?"
        },
        {
            "role": "assistant",
            "content": "Our total sales revenue is 579500."
        }
    ]

    print("TOKEN COUNTER")

    print(
        "Text tokens:",
        count_tokens("Enterprise AI Platform")
    )

    print(
        "Conversation:",
        check_token_limit(sample_messages)
    )
