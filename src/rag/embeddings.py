
from pathlib import Path
import logging
import threading

import numpy as np
from sentence_transformers import SentenceTransformer

from src.rag.document_loader import load_all_documents
from src.rag.chunking import create_document_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_FOLDER = PROJECT_ROOT / "artifacts" / "rag"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

VECTOR_SIZE = 384

BATCH_SIZE = 32

_model = None

_MODEL_LOCK = threading.Lock()

logger = logging.getLogger(__name__)


def get_embedding_model():

    global _model

    if _model is None:

        with _MODEL_LOCK:

            if _model is None:

                logger.info(
                    "Loading embedding model: %s",
                    MODEL_NAME
                )

                _model = SentenceTransformer(
                    MODEL_NAME
                )

                actual_dimension = (
                    _model.get_sentence_embedding_dimension()
                )

                if actual_dimension != VECTOR_SIZE:
                    raise ValueError(
                        f"Expected embedding dimension {VECTOR_SIZE}, "
                        f"received {actual_dimension}"
                    )

    return _model


def validate_chunks(chunks):

    if not isinstance(chunks, list) or not chunks:
        raise ValueError(
            "No valid chunks available for embedding"
        )

    texts = []

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):
            raise ValueError(
                f"Chunk at index {index} must be a dictionary"
            )

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Chunk at index {index} has invalid text"
            )

        texts.append(
            text.strip()
        )

    return texts


def generate_embeddings(chunks):

    texts = validate_chunks(chunks)

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > BATCH_SIZE,
        batch_size=BATCH_SIZE
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    expected_shape = (
        len(texts),
        VECTOR_SIZE
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Generated embeddings contain invalid values"
        )

    logger.info(
        "Generated embeddings for %s chunks",
        len(texts)
    )

    return embeddings


def save_embeddings(chunks, embeddings):

    validate_chunks(chunks)

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    expected_shape = (
        len(chunks),
        VECTOR_SIZE
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Chunk count and embedding dimensions do not match. "
            f"Expected: {expected_shape}, "
            f"received: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Cannot save embeddings containing invalid values"
        )

    ARTIFACT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    embeddings_path = (
        ARTIFACT_FOLDER / "embeddings.npy"
    )

    chunks_path = (
        ARTIFACT_FOLDER / "chunks.npy"
    )

    embeddings_temp = (
        ARTIFACT_FOLDER / "embeddings.tmp.npy"
    )

    chunks_temp = (
        ARTIFACT_FOLDER / "chunks.tmp.npy"
    )

    try:

        np.save(
            embeddings_temp,
            embeddings
        )

        np.save(
            chunks_temp,
            np.array(chunks, dtype=object)
        )

        embeddings_temp.replace(
            embeddings_path
        )

        chunks_temp.replace(
            chunks_path
        )

    finally:

        if embeddings_temp.exists():
            embeddings_temp.unlink()

        if chunks_temp.exists():
            chunks_temp.unlink()

    logger.info(
        "Saved %s embeddings successfully",
        len(chunks)
    )


if __name__ == "__main__":

    documents = load_all_documents()

    if not documents:
        raise ValueError(
            "No documents found. Add documents before generating embeddings."
        )

    chunks = create_document_chunks(
        documents
    )

    embeddings = generate_embeddings(
        chunks
    )

    save_embeddings(
        chunks,
        embeddings
    )

    print("\nEMBEDDING GENERATION COMPLETED")
    print("=" * 45)

    print(
        "Total chunks:",
        len(chunks)
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )

    print(
        "Embedding dimension:",
        embeddings.shape[1]
    )
