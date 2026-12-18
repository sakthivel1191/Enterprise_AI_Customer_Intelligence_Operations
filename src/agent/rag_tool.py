import logging
from src.rag.enhanced_retriever import enhanced_search
logger = logging.getLogger(__name__)
def search_knowledge_base(query):
    if not isinstance(query, str) or not query.strip():
        return {
            "error": "Search query must be valid text."
        }
    query = query.strip()
    try:
        search_response = enhanced_search(query)
        if not isinstance(search_response, dict):
            return {
                "error": "Invalid knowledge search response."
            }
        if "error" in search_response:
            return {
                "error": "Knowledge base search is currently unavailable."
            }
        results = search_response.get("results", [])
        if not results:
            return {
                "query": query,
                "results": [],
                "message": "I don't have information on that."
            }
        formatted_results = []
        for item in results:
            if not isinstance(item, dict):
                continue
            metadata = item.get("metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            score = item.get("rerank_score")
            if score is None:
                score = item.get("score")
            if score is not None:
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    score = None
            formatted_results.append({
                "text": str(item.get("text", "")),
                "source": str(metadata.get("source", "Unknown")),
                "page": metadata.get("page"),
                "score": score
            })
        return {
            "query": query,
            "rewritten_query": search_response.get(
                "rewritten_query"
            ),
            "results": formatted_results,
            "result_count": len(formatted_results)
        }
    except Exception:
        logger.exception("Knowledge base search failed.")
        return {
            "error": "Knowledge base search is currently unavailable."
        }
if __name__ == "__main__":
    result = search_knowledge_base(
        "What programming skills does Arun have?"
    )
    print("KNOWLEDGE BASE SEARCH")
    print(result)
