
import hashlib
import json
import logging
import time
from pathlib import Path

from src.rag.document_loader import (
    load_pdf,
    load_docx,
    load_txt,
    load_csv
)
from src.rag.chunking import create_document_chunks
from src.rag.embeddings import generate_embeddings
from src.rag.vector_store import (
    create_vector_store,
    store_embeddings,
    delete_obsolete_source_chunks
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

MANIFEST_FILE = PROCESSED_FOLDER / "ingestion_manifest.json"
SUMMARY_FILE = PROCESSED_FOLDER / "ingestion_summary.json"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv"
}

logger = logging.getLogger(__name__)


def calculate_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def load_manifest():
    if not MANIFEST_FILE.exists():
        return {}

    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
            manifest = json.load(file)

        if not isinstance(manifest, dict):
            raise ValueError("Manifest must contain a JSON object")

        for source, entry in manifest.items():
            if not isinstance(source, str) or not isinstance(entry, dict):
                raise ValueError("Manifest contains an invalid entry")

            if not isinstance(entry.get("hash"), str):
                raise ValueError(
                    f"Manifest entry has an invalid hash: {source}"
                )

        return manifest

    except (json.JSONDecodeError, OSError, ValueError) as error:
        logger.exception("Could not safely read ingestion manifest")
        raise RuntimeError(
            "Unable to safely read the ingestion manifest"
        ) from error


def save_manifest(manifest):
    PROCESSED_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = MANIFEST_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    temporary_file.replace(MANIFEST_FILE)


def load_document(file_path):
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension == ".docx":
        return load_docx(file_path)

    if extension == ".txt":
        return load_txt(file_path)

    if extension == ".csv":
        return load_csv(file_path)

    raise ValueError(
        f"Unsupported file extension: {extension}"
    )


def discover_documents():
    if not DOCUMENT_FOLDER.exists():
        raise FileNotFoundError(
            f"Document folder does not exist: {DOCUMENT_FOLDER}"
        )

    return sorted(
        file_path
        for file_path in DOCUMENT_FOLDER.rglob("*")
        if (
            file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    )


def create_manifest_key(file_path):
    return str(
        file_path.relative_to(PROJECT_ROOT)
    ).replace("\\", "/")


def attach_source_metadata(document, source):
    if not isinstance(document, list):
        raise ValueError(
            f"Document loader returned invalid data for {source}"
        )

    processed_document = []

    for section in document:
        if not isinstance(section, dict):
            raise ValueError(
                f"Invalid document section found in {source}"
            )

        text = section.get("text")

        if not isinstance(text, str) or not text.strip():
            continue

        metadata = section.get("metadata")

        if not isinstance(metadata, dict):
            metadata = {}

        metadata = dict(metadata)
        metadata["source"] = source

        page = section.get("page")

        if page is not None:
            metadata["page"] = page

        processed_document.append({
            "text": text,
            "metadata": metadata
        })

    if not processed_document:
        raise ValueError(
            f"No usable text sections found in {source}"
        )

    return processed_document


def validate_chunks(chunks, source):
    if not isinstance(chunks, list):
        raise ValueError(
            f"Invalid chunks returned for {source}"
        )

    validated_chunks = []
    seen_chunk_ids = set()

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError(
                f"Invalid chunk found in {source}"
            )

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")
        metadata = chunk.get("metadata")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"Invalid chunk ID found in {source}"
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Invalid chunk text found in {source}"
            )

        if not isinstance(metadata, dict):
            raise ValueError(
                f"Invalid chunk metadata found in {source}"
            )

        chunk_id = chunk_id.strip()

        if chunk_id in seen_chunk_ids:
            raise ValueError(
                f"Duplicate chunk ID found in {source}: {chunk_id}"
            )

        normalized_chunk = dict(chunk)
        normalized_metadata = dict(metadata)

        normalized_metadata["source"] = source

        normalized_chunk["chunk_id"] = chunk_id
        normalized_chunk["text"] = text.strip()
        normalized_chunk["metadata"] = normalized_metadata

        seen_chunk_ids.add(chunk_id)
        validated_chunks.append(normalized_chunk)

    return validated_chunks


def verify_file_unchanged(file_path, expected_hash):
    current_hash = calculate_file_hash(file_path)

    if current_hash != expected_hash:
        raise RuntimeError(
            f"File changed during ingestion: {file_path}"
        )


def run_ingestion():
    start_time = time.time()

    logger.info("Starting document ingestion")

    PROCESSED_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    documents = discover_documents()

    if not documents:
        raise ValueError(
            "No supported documents found. "
            "Existing manifest and Qdrant data were preserved."
        )

    previous_manifest = load_manifest()

    discovered_files = {
        create_manifest_key(file_path): file_path
        for file_path in documents
    }

    updated_manifest = dict(previous_manifest)

    new_files = []
    modified_files = []
    unchanged_files = []
    failed_files = []

    changed_chunks = {}
    processed_hashes = {}
    all_chunks = []

    for manifest_key, file_path in discovered_files.items():
        try:
            file_hash = calculate_file_hash(file_path)

            previous_entry = previous_manifest.get(
                manifest_key,
                {}
            )

            if previous_entry.get("hash") == file_hash:
                unchanged_files.append(manifest_key)

                logger.info(
                    "Skipping unchanged file: %s",
                    file_path.name
                )

                continue

            logger.info(
                "Processing file: %s",
                file_path.name
            )

            document = load_document(file_path)

            verify_file_unchanged(
                file_path,
                file_hash
            )

            document = attach_source_metadata(
                document,
                manifest_key
            )

            chunks = create_document_chunks(document)

            chunks = validate_chunks(
                chunks,
                manifest_key
            )

            if not chunks:
                raise ValueError(
                    "Document produced no chunks"
                )

            verify_file_unchanged(
                file_path,
                file_hash
            )

            changed_chunks[manifest_key] = chunks
            processed_hashes[manifest_key] = file_hash
            all_chunks.extend(chunks)

            if previous_entry:
                modified_files.append(manifest_key)
            else:
                new_files.append(manifest_key)

        except Exception as error:
            failed_files.append({
                "file": manifest_key,
                "error": str(error)
            })

            logger.exception(
                "Failed to process file: %s",
                file_path.name
            )

    deleted_files = sorted(
        set(previous_manifest) - set(discovered_files)
    )

    client = None
    stored_chunks = 0
    deleted_chunks = 0

    try:
        if changed_chunks or deleted_files:
            for source, expected_hash in processed_hashes.items():
                verify_file_unchanged(
                    discovered_files[source],
                    expected_hash
                )

            client = create_vector_store(
                reset=False
            )

            if all_chunks:
                embeddings = generate_embeddings(
                    all_chunks
                )

                stored_chunks = store_embeddings(
                    client,
                    all_chunks,
                    embeddings
                )

            for source, chunks in changed_chunks.items():
                keep_chunk_ids = {
                    chunk["chunk_id"]
                    for chunk in chunks
                }

                deleted_chunks += delete_obsolete_source_chunks(
                    client,
                    source,
                    keep_chunk_ids
                )

            for source in deleted_files:
                deleted_chunks += delete_obsolete_source_chunks(
                    client,
                    source
                )

    except Exception:
        logger.exception(
            "Vector database synchronization failed"
        )
        raise

    finally:
        if client is not None:
            client.close()

    for source, expected_hash in processed_hashes.items():
        verify_file_unchanged(
            discovered_files[source],
            expected_hash
        )

    for source, chunks in changed_chunks.items():
        updated_manifest[source] = {
            "hash": processed_hashes[source],
            "chunks": len(chunks)
        }

    for source in deleted_files:
        updated_manifest.pop(source, None)

    save_manifest(updated_manifest)

    if changed_chunks or deleted_files:
        from src.rag.hybrid_search import invalidate_bm25_cache

        invalidate_bm25_cache()

    elapsed_time = round(
        time.time() - start_time,
        2
    )

    summary = {
        "total_discovered": len(documents),
        "new_files": len(new_files),
        "modified_files": len(modified_files),
        "unchanged_files": len(unchanged_files),
        "deleted_files": len(deleted_files),
        "indexed_files": len(changed_chunks),
        "total_chunks": sum(
            len(chunks)
            for chunks in changed_chunks.values()
        ),
        "stored_chunks": stored_chunks,
        "deleted_chunks": deleted_chunks,
        "failed_files": len(failed_files),
        "failed_file_details": failed_files,
        "execution_time_seconds": elapsed_time
    }

    temporary_summary = SUMMARY_FILE.with_suffix(".tmp")

    with open(
        temporary_summary,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    temporary_summary.replace(SUMMARY_FILE)

    logger.info(
        "Document ingestion completed: %s",
        summary
    )

    return summary


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    summary = run_ingestion()

    print("\n========== INGESTION SUMMARY ==========")

    print(f"Documents discovered: {summary['total_discovered']}")
    print(f"New files: {summary['new_files']}")
    print(f"Modified files: {summary['modified_files']}")
    print(f"Unchanged files: {summary['unchanged_files']}")
    print(f"Deleted files: {summary['deleted_files']}")
    print(f"Indexed files: {summary['indexed_files']}")
    print(f"Total chunks: {summary['total_chunks']}")
    print(f"Stored chunks: {summary['stored_chunks']}")
    print(f"Deleted chunks: {summary['deleted_chunks']}")
    print(f"Failed files: {summary['failed_files']}")
    print(
        f"Execution time: {summary['execution_time_seconds']} seconds"
    )

    print("=======================================\n")


if __name__ == "__main__":
    main()
