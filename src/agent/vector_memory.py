
import json
import logging
import math
import os
import threading

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


MEMORY_FILE = Path("data/processed/agent_vector_memory.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = None

MODEL_LOCK = threading.Lock()
MEMORY_LOCK = threading.RLock()

logger = logging.getLogger(__name__)


def get_model():

    global model

    if model is None:

        with MODEL_LOCK:

            if model is None:
                model = SentenceTransformer(MODEL_NAME)

    return model


def validate_session_id(session_id):

    if not isinstance(session_id, str):
        raise ValueError("Session ID must be a string.")

    session_id = session_id.strip()

    if not session_id or len(session_id) > 64:
        raise ValueError("Invalid session ID.")

    return session_id


def load_memories():

    if not MEMORY_FILE.exists():
        return []

    try:

        with MEMORY_FILE.open("r", encoding="utf-8") as file:
            memories = json.load(file)

        if not isinstance(memories, list):
            raise ValueError(
                "Vector memory file must contain a JSON list."
            )

        return memories

    except (json.JSONDecodeError, OSError, ValueError) as error:

        raise RuntimeError(
            "Unable to load valid vector memories."
        ) from error


def save_memories(memories):

    if not isinstance(memories, list):
        raise ValueError("Memories must be a list.")

    MEMORY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = MEMORY_FILE.with_name(
        MEMORY_FILE.name + ".tmp"
    )

    try:

        with temporary_file.open("w", encoding="utf-8") as file:

            json.dump(
                memories,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

            file.flush()

        os.replace(
            temporary_file,
            MEMORY_FILE
        )

    finally:

        if temporary_file.exists():
            temporary_file.unlink()


def validate_embedding(embedding):

    vector = np.asarray(
        embedding,
        dtype=np.float32
    )

    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Invalid embedding dimensions.")

    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains invalid values.")

    return vector


def save_memory(text, session_id="default"):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Memory text cannot be empty.")

    session_id = validate_session_id(session_id)

    text = text.strip()

    embedding = validate_embedding(
        get_model().encode(
            text,
            normalize_embeddings=True
        )
    ).tolist()

    record = {
        "session_id": session_id,
        "text": text,
        "embedding": embedding
    }

    with MEMORY_LOCK:

        memories = load_memories()
        memories.append(record)
        save_memories(memories)

    return {
        "status": "saved",
        "session_id": session_id,
        "text": text
    }


def search_memories(query, top_k=3, session_id=None):

    if not isinstance(query, str) or not query.strip():
        return []

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        return []

    if session_id is not None:
        session_id = validate_session_id(session_id)

    with MEMORY_LOCK:

        memories = load_memories()

    if session_id is not None:

        memories = [
            memory
            for memory in memories
            if isinstance(memory, dict)
            and memory.get("session_id") == session_id
        ]

    if not memories:
        return []

    query_embedding = validate_embedding(
        get_model().encode(
            query.strip(),
            normalize_embeddings=True
        )
    )

    results = []

    for memory in memories:

        if not isinstance(memory, dict):
            continue

        try:

            memory_embedding = validate_embedding(
                memory["embedding"]
            )

            if memory_embedding.shape != query_embedding.shape:
                continue

            memory_session_id = memory["session_id"]
            memory_text = memory["text"]

            if not isinstance(memory_session_id, str):
                continue

            if not isinstance(memory_text, str):
                continue

            score = float(
                np.dot(query_embedding, memory_embedding)
            )

            results.append({
                "session_id": memory_session_id,
                "text": memory_text,
                "similarity": round(score, 4)
            })

        except (KeyError, TypeError, ValueError):
            continue

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]


def delete_session_memories(session_id):

    session_id = validate_session_id(session_id)

    with MEMORY_LOCK:

        memories = load_memories()

        remaining_memories = [
            memory
            for memory in memories
            if not (
                isinstance(memory, dict)
                and memory.get("session_id") == session_id
            )
        ]

        save_memories(remaining_memories)

    return {
        "status": "deleted",
        "session_id": session_id,
        "deleted_count": len(memories) - len(remaining_memories)
    }


if __name__ == "__main__":

    print("VECTOR MEMORY")
    print("Semantic memory storage configured.")
    print("Embedding model: Lazy loading enabled")
