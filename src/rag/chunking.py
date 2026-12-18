
import hashlib
import logging
import re

from src.rag.document_loader import load_all_documents


logger = logging.getLogger(__name__)


def split_text(text, chunk_size=1000, chunk_overlap=200):
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise ValueError("chunk_size must be an integer")

    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
        raise ValueError("chunk_overlap must be an integer")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(0, end - chunk_overlap)

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def create_document_chunks(
    documents,
    chunk_size=1000,
    chunk_overlap=200
):
    if not isinstance(documents, list):
        raise TypeError("documents must be a list")

    all_chunks = []
    seen_chunk_ids = set()

    for document_index, document in enumerate(documents):
        if not isinstance(document, dict):
            continue

        text = document.get("text")

        if not isinstance(text, str) or not text.strip():
            continue

        metadata = document.get("metadata")

        if not isinstance(metadata, dict):
            metadata = {}

        source = metadata.get(
            "source",
            f"unknown_source_{document_index}"
        )

        source = str(source).strip().replace("\\", "/")

        if not source:
            source = f"unknown_source_{document_index}"

        page = metadata.get("page")

        text_chunks = split_text(
            text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for chunk_index, chunk_text in enumerate(text_chunks):
            chunk_hash = hashlib.sha256(
                (
                    f"{source}|{page}|{chunk_index}|{chunk_text}"
                ).encode("utf-8")
            ).hexdigest()[:32]

            if chunk_hash in seen_chunk_ids:
                continue

            seen_chunk_ids.add(chunk_hash)

            all_chunks.append({
                "chunk_id": chunk_hash,
                "text": chunk_text,
                "metadata": {
                    **metadata,
                    "source": source,
                    "page": page,
                    "chunk_index": chunk_index
                }
            })

    logger.info(
        "Created %s chunks from %s documents",
        len(all_chunks),
        len(documents)
    )

    return all_chunks


if __name__ == "__main__":
    documents = load_all_documents()

    chunks = create_document_chunks(documents)

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")

    if chunks:
        print(chunks[0])
