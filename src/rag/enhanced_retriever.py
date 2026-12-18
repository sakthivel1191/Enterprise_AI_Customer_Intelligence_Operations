
import os
import logging

from src.rag.query_enhancement import (
    rewrite_query,
    generate_hypothetical_document
)

from src.rag.hybrid_search import (
    hybrid_search,
    reciprocal_rank_fusion
)

from src.rag.reranker import rerank_documents


logger = logging.getLogger(__name__)


ENABLE_QUERY_REWRITE = (
    os.getenv("RAG_ENABLE_QUERY_REWRITE", "false").lower()
    in {"true", "1", "yes"}
)

ENABLE_HYDE = (
    os.getenv("RAG_ENABLE_HYDE", "false").lower()
    in {"true", "1", "yes"}
)


def validate_documents(documents):

    if not isinstance(documents, list):
        return []

    valid_documents = []

    for document in documents:

        if not isinstance(document, dict):
            continue

        text = document.get("text")

        metadata = document.get("metadata")

        if not isinstance(text, str) or not text.strip():
            continue

        if not isinstance(metadata, dict):
            continue

        valid_documents.append(document)

    return valid_documents


def enhanced_search(query, top_k=5):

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

    original_query = query.strip()
    rewritten_query = original_query
    hypothetical_document = None

    if ENABLE_QUERY_REWRITE:

        try:

            result = rewrite_query(original_query)

            if (
                isinstance(result, str)
                and result.strip()
            ):
                rewritten_query = result.strip()

        except Exception:

            logger.exception(
                "Query rewriting failed. Using original query."
            )

    if ENABLE_HYDE:

        try:

            result = generate_hypothetical_document(
                original_query
            )

            if (
                isinstance(result, str)
                and result.strip()
                and result.strip() != original_query
            ):
                hypothetical_document = result.strip()

        except Exception:

            logger.exception(
                "HyDE generation failed."
            )

    try:

        rewritten_results = hybrid_search(
            rewritten_query,
            top_k=10
        )

        rewritten_results = validate_documents(
            rewritten_results
        )

    except Exception:

        logger.exception(
            "Primary hybrid retrieval failed."
        )

        rewritten_results = []

    hyde_results = []

    if hypothetical_document:

        try:

            result = hybrid_search(
                hypothetical_document,
                top_k=10
            )

            hyde_results = validate_documents(
                result
            )

        except Exception:

            logger.exception(
                "HyDE retrieval failed."
            )

    if hyde_results and rewritten_results:

        try:

            combined_results = reciprocal_rank_fusion(
                rewritten_results,
                hyde_results
            )

            combined_results = validate_documents(
                combined_results
            )

        except Exception:

            logger.exception(
                "Reciprocal rank fusion failed."
            )

            combined_results = rewritten_results + hyde_results

    elif hyde_results:

        combined_results = hyde_results

    else:

        combined_results = rewritten_results

    if not combined_results:

        logger.warning(
            "No documents retrieved for query: %s",
            original_query
        )

        return {
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "results": []
        }

    try:

        reranked_results = rerank_documents(
            original_query,
            combined_results,
            top_k=top_k
        )

        reranked_results = validate_documents(
            reranked_results
        )

        if not reranked_results:
            reranked_results = combined_results[:top_k]

    except Exception:

        logger.exception(
            "Reranking failed. Using hybrid retrieval results."
        )

        reranked_results = combined_results[:top_k]

    logger.info(
        "Enhanced search completed | Retrieved: %s | Reranked: %s | Query rewrite: %s | HyDE: %s",
        len(combined_results),
        len(reranked_results),
        ENABLE_QUERY_REWRITE,
        ENABLE_HYDE
    )

    return {
        "original_query": original_query,
        "rewritten_query": rewritten_query,
        "results": reranked_results
    }


if __name__ == "__main__":

    query = "What programming skills does Arun have?"

    result = enhanced_search(query)

    print("\nENHANCED RAG SEARCH RESULTS")
    print("=" * 50)

    print(
        "Original query:",
        result["original_query"]
    )

    print(
        "Rewritten query:",
        result["rewritten_query"]
    )

    for index, document in enumerate(
        result["results"],
        start=1
    ):

        print(f"\nResult {index}")

        print(
            "Rerank score:",
            round(document.get("rerank_score", 0.0), 4)
        )

        print(
            "Source:",
            document.get("metadata", {}).get(
                "source",
                "Unknown"
            )
        )

        print(
            "Text:",
            document.get("text", "")
        )
