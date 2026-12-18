
from pathlib import Path
import logging

import numpy as np
from qdrant_client import QdrantClient

from src.rag.embeddings import (
    get_embedding_model,
    VECTOR_SIZE
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTOR_DB_FOLDER = PROJECT_ROOT / "artifacts" / "qdrant"

COLLECTION_NAME = "enterprise_knowledge"

logger = logging.getLogger(__name__)


def semantic_search(query, top_k=3):

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Search query cannot be empty"
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
        or top_k > 100
    ):
        raise ValueError(
            "top_k must be between 1 and 100"
        )

    if not VECTOR_DB_FOLDER.exists():
        raise FileNotFoundError(
            f"Qdrant database folder not found: {VECTOR_DB_FOLDER}"
        )

    model = get_embedding_model()

    query_embedding = model.encode(
        query.strip(),
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if query_embedding.shape != (VECTOR_SIZE,):
        raise ValueError(
            f"Expected embedding dimension {VECTOR_SIZE}, "
            f"received {query_embedding.shape}"
        )

    if not np.isfinite(query_embedding).all():
        raise ValueError(
            "Query embedding contains invalid values"
        )

    client = QdrantClient(
        path=str(VECTOR_DB_FOLDER)
    )

    try:

        if not client.collection_exists(COLLECTION_NAME):
            raise ValueError(
                f"Qdrant collection '{COLLECTION_NAME}' does not exist. "
                "Please ingest documents first."
            )

        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding.tolist(),
            limit=top_k,
            with_payload=True
        ).points

        retrieved_documents = []

        for result in results:

            payload = result.payload or {}

            text = payload.get("text")
            metadata = payload.get("metadata")
            chunk_id = payload.get("chunk_id")

            if not isinstance(text, str) or not text.strip():
                logger.warning(
                    "Skipping Qdrant result with missing text"
                )
                continue

            if not isinstance(metadata, dict):
                metadata = {}

            try:
                score = float(result.score)
            except (TypeError, ValueError):
                score = 0.0

            retrieved_documents.append({
                "chunk_id": chunk_id,
                "score": score,
                "text": text.strip(),
                "metadata": metadata
            })

        logger.info(
            "Semantic search completed | "
            "Results returned: %s | Requested: %s",
            len(retrieved_documents),
            top_k
        )

        return retrieved_documents

    finally:
        client.close()


if __name__ == "__main__":

    query = "What programming skills does Arun have?"

    results = semantic_search(query)

    print("\nSEMANTIC SEARCH RESULTS")
    print("=" * 45)

    print("Query:", query)

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print(
            "Chunk ID:",
            result["chunk_id"]
        )

        print(
            "Score:",
            round(result["score"], 4)
        )

        print(
            "Source:",
            result["metadata"].get("source", "Unknown")
        )

        print(
            "Text:",
            result["text"]
        )
