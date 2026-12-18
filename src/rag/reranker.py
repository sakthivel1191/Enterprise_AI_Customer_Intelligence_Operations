
import logging
import math
import threading

import numpy as np
from sentence_transformers import CrossEncoder

from src.rag.hybrid_search import hybrid_search


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker_model = None
_MODEL_LOCK = threading.Lock()

logger = logging.getLogger(__name__)


def get_reranker_model():

    global _reranker_model

    if _reranker_model is None:

        with _MODEL_LOCK:

            if _reranker_model is None:

                logger.info(
                    "Loading reranker model: %s",
                    MODEL_NAME
                )

                _reranker_model = CrossEncoder(
                    MODEL_NAME
                )

    return _reranker_model


def rerank_documents(query, documents, top_k=5):

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "A valid query is required."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
        or top_k > 100
    ):
        raise ValueError(
            "top_k must be between 1 and 100."
        )

    if not isinstance(documents, list):
        raise ValueError(
            "Documents must be provided as a list."
        )

    if not documents:
        return []

    valid_documents = []

    for document in documents:

        if not isinstance(document, dict):
            continue

        text = document.get("text")

        if not isinstance(text, str) or not text.strip():
            continue

        valid_documents.append(document)

    if not valid_documents:
        return []

    model = get_reranker_model()

    pairs = [
        (query.strip(), document["text"])
        for document in valid_documents
    ]

    scores = model.predict(
        pairs,
        show_progress_bar=False
    )

    scores = np.asarray(scores).reshape(-1)

    if len(scores) != len(valid_documents):
        raise ValueError(
            "Reranker returned an unexpected number of scores."
        )

    reranked_results = []

    for document, score in zip(valid_documents, scores):

        score = float(score)

        if not math.isfinite(score):
            logger.warning(
                "Ignoring document with invalid reranker score."
            )
            continue

        result = document.copy()

        result["rerank_score"] = score

        reranked_results.append(result)

    reranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    final_results = reranked_results[:top_k]

    logger.info(
        "Reranking completed | Input: %s | Output: %s",
        len(valid_documents),
        len(final_results)
    )

    return final_results


def search_with_reranking(query, top_k=5):

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "A valid search query is required."
        )

    initial_results = hybrid_search(
        query,
        top_k=20
    )

    return rerank_documents(
        query,
        initial_results,
        top_k=top_k
    )


if __name__ == "__main__":

    query = "What programming skills does Arun have?"

    results = search_with_reranking(query)

    print("\nRERANKED SEARCH RESULTS")
    print("=" * 45)

    print("Query:", query)

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print(
            "Rerank Score:",
            round(result["rerank_score"], 4)
        )

        print(
            "Source:",
            result.get("metadata", {}).get(
                "source",
                "Unknown"
            )
        )

        print("Text:", result["text"])
