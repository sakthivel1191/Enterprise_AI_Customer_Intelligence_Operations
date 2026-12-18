
import logging
import threading

from rank_bm25 import BM25Okapi

from src.rag.retriever import semantic_search
from src.rag.document_loader import load_all_documents
from src.rag.chunking import create_document_chunks


logger = logging.getLogger(__name__)

BM25_LOCK = threading.RLock()

_CACHED_BM25 = None
_CACHED_CHUNKS = None


def tokenize(text):

    if not isinstance(text, str):
        return []

    return text.lower().split()


def get_document_key(document):

    metadata = document.get("metadata") or {}

    return (
        document.get("text", ""),
        str(metadata.get("source", "")),
        str(metadata.get("page", ""))
    )


def reciprocal_rank_fusion(
    vector_results,
    bm25_results,
    k=60
):

    if not isinstance(vector_results, list):
        vector_results = []

    if not isinstance(bm25_results, list):
        bm25_results = []

    if (
        not isinstance(k, int)
        or isinstance(k, bool)
        or k < 1
    ):
        raise ValueError("k must be a positive integer")

    scores = {}
    documents = {}

    for result_list in [vector_results, bm25_results]:

        for rank, document in enumerate(result_list, start=1):

            if not isinstance(document, dict):
                continue

            text = document.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            key = get_document_key(document)

            scores[key] = (
                scores.get(key, 0.0)
                + 1.0 / (k + rank)
            )

            documents[key] = document

    ranked_keys = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    results = []

    for key in ranked_keys:

        document = documents[key].copy()

        document["rrf_score"] = float(scores[key])

        results.append(document)

    return results


def get_bm25_index():

    global _CACHED_BM25
    global _CACHED_CHUNKS

    with BM25_LOCK:

        if (
            _CACHED_BM25 is not None
            and _CACHED_CHUNKS is not None
        ):
            return _CACHED_BM25, _CACHED_CHUNKS

        documents = load_all_documents()

        if not documents:
            logger.warning(
                "No documents available for BM25 indexing"
            )
            return None, []

        chunks = create_document_chunks(documents)

        if not chunks:
            logger.warning(
                "No document chunks available for BM25 indexing"
            )
            return None, []

        valid_chunks = []

        for chunk in chunks:

            if not isinstance(chunk, dict):
                continue

            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            valid_chunks.append(chunk)

        if not valid_chunks:
            return None, []

        tokenized_chunks = [
            tokenize(chunk["text"])
            for chunk in valid_chunks
        ]

        tokenized_chunks = [
            tokens
            for tokens in tokenized_chunks
            if tokens
        ]

        if not tokenized_chunks:
            return None, []

        # Keep chunks aligned with tokenized documents.
        valid_chunks = [
            chunk
            for chunk in valid_chunks
            if tokenize(chunk["text"])
        ]

        _CACHED_BM25 = BM25Okapi(tokenized_chunks)
        _CACHED_CHUNKS = valid_chunks

        logger.info(
            "BM25 index created with %s chunks",
            len(valid_chunks)
        )

        return _CACHED_BM25, _CACHED_CHUNKS


def bm25_search(query, chunks, top_k=5):

    if not isinstance(query, str) or not query.strip():
        return []

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
        or top_k > 100
    ):
        raise ValueError(
            "top_k must be between 1 and 100"
        )

    if not isinstance(chunks, list) or not chunks:
        return []

    valid_chunks = []

    for chunk in chunks:

        if not isinstance(chunk, dict):
            continue

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            continue

        valid_chunks.append(chunk)

    if not valid_chunks:
        return []

    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in valid_chunks
    ]

    if not any(tokenized_chunks):
        return []

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    bm25 = BM25Okapi(tokenized_chunks)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )[:top_k]

    results = []

    for index in ranked_indices:

        chunk = valid_chunks[index]

        results.append({
            "text": chunk["text"],
            "metadata": chunk.get("metadata") or {},
            "score": float(scores[index])
        })

    return results


def hybrid_search(query, top_k=5):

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

    # Vector search
    vector_results = semantic_search(
        query,
        top_k=top_k
    )

    if not isinstance(vector_results, list):
        vector_results = []

    # Cached BM25 search
    bm25, chunks = get_bm25_index()

    bm25_results = []

    if bm25 is not None and chunks:

        query_tokens = tokenize(query)

        if query_tokens:

            scores = bm25.get_scores(query_tokens)

            ranked_indices = sorted(
                range(len(scores)),
                key=lambda index: scores[index],
                reverse=True
            )[:top_k]

            for index in ranked_indices:

                chunk = chunks[index]

                bm25_results.append({
                    "text": chunk["text"],
                    "metadata": chunk.get("metadata") or {},
                    "score": float(scores[index])
                })

    # Combine vector and BM25 results
    combined_results = reciprocal_rank_fusion(
        vector_results,
        bm25_results
    )

    logger.info(
        "Hybrid search completed | "
        "Vector results: %s | BM25 results: %s | "
        "Combined results: %s",
        len(vector_results),
        len(bm25_results),
        len(combined_results)
    )

    return combined_results[:top_k]


if __name__ == "__main__":

    query = "What programming skills does Arun have?"

    results = hybrid_search(query)

    print("\nHYBRID SEARCH RESULTS")
    print("=" * 45)

    print("Query:", query)

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print(
            "RRF Score:",
            round(result["rrf_score"], 5)
        )

        print(
            "Source:",
            result["metadata"].get("source", "Unknown")
        )

        print("Text:", result["text"])
