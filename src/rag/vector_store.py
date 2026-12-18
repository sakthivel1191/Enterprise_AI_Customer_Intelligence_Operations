
import logging
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTOR_DB_FOLDER = PROJECT_ROOT / "artifacts" / "qdrant"

COLLECTION_NAME = "enterprise_knowledge"

VECTOR_SIZE = 384

BATCH_SIZE = 100


def create_vector_store(reset=False):
    if not isinstance(reset, bool):
        raise ValueError("reset must be a boolean")

    VECTOR_DB_FOLDER.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(VECTOR_DB_FOLDER))

    collections = client.get_collections().collections

    collection_exists = any(
        collection.name == COLLECTION_NAME
        for collection in collections
    )

    if reset and collection_exists:
        client.delete_collection(collection_name=COLLECTION_NAME)
        collection_exists = False

    if not collection_exists:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

    else:
        collection_info = client.get_collection(
            collection_name=COLLECTION_NAME
        )

        vectors_config = collection_info.config.params.vectors

        if not isinstance(vectors_config, models.VectorParams):
            client.close()
            raise ValueError("Collection must use a single dense vector")

        if vectors_config.size != VECTOR_SIZE:
            client.close()
            raise ValueError(
                f"Collection dimension mismatch: expected {VECTOR_SIZE}, "
                f"found {vectors_config.size}"
            )

        if vectors_config.distance != models.Distance.COSINE:
            client.close()
            raise ValueError("Collection must use cosine distance")

    return client


def validate_embeddings(chunks, embeddings):
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks must be a non-empty list")

    vectors = np.asarray(embeddings, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array")

    if vectors.shape[0] != len(chunks):
        raise ValueError("Number of embeddings must match number of chunks")

    if vectors.shape[1] != VECTOR_SIZE:
        raise ValueError(
            f"Expected embedding dimension {VECTOR_SIZE}, "
            f"received {vectors.shape[1]}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain invalid numeric values")

    return vectors


def create_point_id(chunk_id):
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("chunk_id must be a non-empty string")

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            chunk_id.strip()
        )
    )


def store_embeddings(client, chunks, embeddings):
    if client is None:
        raise ValueError("A valid Qdrant client is required")

    vectors = validate_embeddings(chunks, embeddings)

    validated_chunks = []
    seen_chunk_ids = set()

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Every chunk must be a dictionary")

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")
        metadata = chunk.get("metadata")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Every chunk must have a valid chunk_id")

        chunk_id = chunk_id.strip()

        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id found: {chunk_id}")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every chunk must contain non-empty text")

        if not isinstance(metadata, dict):
            raise ValueError("Every chunk must contain metadata")

        source = metadata.get("source")

        if not isinstance(source, str) or not source.strip():
            raise ValueError("Every chunk must contain a valid source")

        seen_chunk_ids.add(chunk_id)

        validated_chunks.append({
            "chunk_id": chunk_id,
            "text": text.strip(),
            "metadata": dict(metadata)
        })

    total_stored = 0

    for start in range(0, len(validated_chunks), BATCH_SIZE):
        batch_chunks = validated_chunks[start:start + BATCH_SIZE]
        batch_vectors = vectors[start:start + BATCH_SIZE]

        points = []

        for chunk, vector in zip(batch_chunks, batch_vectors):
            points.append(
                models.PointStruct(
                    id=create_point_id(chunk["chunk_id"]),
                    vector=vector.tolist(),
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk["text"],
                        "metadata": chunk["metadata"]
                    }
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        total_stored += len(points)

    logger.info("Stored %s embeddings in Qdrant", total_stored)

    return total_stored


def delete_obsolete_source_chunks(
    client,
    source,
    keep_chunk_ids=None
):
    if client is None:
        raise ValueError("A valid Qdrant client is required")

    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")

    if keep_chunk_ids is not None:
        if not isinstance(keep_chunk_ids, (set, list, tuple)):
            raise ValueError(
                "keep_chunk_ids must be a set, list, tuple, or None"
            )

        if any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in keep_chunk_ids
        ):
            raise ValueError(
                "keep_chunk_ids must contain only non-empty strings"
            )

        keep_chunk_ids = {
            chunk_id.strip()
            for chunk_id in keep_chunk_ids
        }

    source_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.source",
                match=models.MatchValue(value=source.strip())
            )
        ]
    )

    obsolete_point_ids = []
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=source_filter,
            limit=256,
            offset=offset,
            with_payload=["chunk_id"],
            with_vectors=False
        )

        for record in records:
            payload = record.payload or {}
            chunk_id = payload.get("chunk_id")

            if (
                keep_chunk_ids is None
                or chunk_id not in keep_chunk_ids
            ):
                obsolete_point_ids.append(record.id)

        if next_offset is None:
            break

        offset = next_offset

    if not obsolete_point_ids:
        return 0

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.PointIdsList(
            points=obsolete_point_ids
        ),
        wait=True
    )

    logger.info(
        "Deleted %s obsolete chunks for source %s",
        len(obsolete_point_ids),
        source
    )

    return len(obsolete_point_ids)
