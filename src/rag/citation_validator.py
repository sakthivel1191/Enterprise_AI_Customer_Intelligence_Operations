
import re
import logging

from pathlib import Path


logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(
    r"\[Source:\s*(?P<source>[^,\]]+?)"
    r"(?:,\s*Page\s*(?P<page>\d+))?\s*\]",
    re.IGNORECASE
)


def normalize_source(source):

    if not isinstance(source, str):
        return ""

    return Path(
        source.strip().replace("\\", "/")
    ).name.lower()


def extract_citations(answer):

    if not isinstance(answer, str):
        return []

    citations = []

    for match in CITATION_PATTERN.finditer(answer):

        source = match.group("source").strip()
        page = match.group("page")

        citations.append({
            "source": source,
            "normalized_source": normalize_source(source),
            "page": int(page) if page else None,
            "start": match.start(),
            "end": match.end()
        })

    return citations


def build_valid_sources(documents):

    valid_sources = {}

    for document in documents or []:

        if not isinstance(document, dict):
            continue

        metadata = document.get("metadata", {})

        if not isinstance(metadata, dict):
            continue

        source = metadata.get("source")

        if not source:
            continue

        normalized = normalize_source(source)

        if not normalized:
            continue

        valid_sources.setdefault(
            normalized,
            set()
        )

        page = metadata.get("page")

        if page is not None:

            try:
                valid_sources[normalized].add(int(page))

            except (TypeError, ValueError):
                logger.warning(
                    "Invalid page metadata for source %s",
                    source
                )

    return valid_sources


def validate_citations(answer, documents):

    citations = extract_citations(answer)

    valid_sources = build_valid_sources(documents)

    results = []

    for citation in citations:

        normalized = citation["normalized_source"]

        source_exists = normalized in valid_sources

        page = citation["page"]

        if not source_exists:

            valid = False
            reason = "Source was not present in retrieved documents"

        elif page is not None and (
            page not in valid_sources[normalized]
        ):

            valid = False
            reason = "Page number could not be verified in retrieved documents"

        else:

            valid = True
            reason = None

        results.append({
            "source": citation["source"],
            "page": page,
            "valid": valid,
            "reason": reason
        })

    return {
        "has_citations": bool(citations),
        "all_valid": bool(citations) and all(
            item["valid"] for item in results
        ),
        "citation_count": len(citations),
        "valid_count": sum(
            item["valid"] for item in results
        ),
        "invalid_count": sum(
            not item["valid"] for item in results
        ),
        "citations": results
    }


def enforce_citations(answer, documents):

    if not isinstance(answer, str) or not answer.strip():
        return "I don't have information on that."

    validation = validate_citations(
        answer,
        documents
    )

    if not validation["has_citations"]:

        logger.warning(
            "Answer did not contain any source citations"
        )

        return "I don't have information on that."

    if validation["invalid_count"] == 0:
        return answer.strip()

    valid_citations = {
        (
            normalize_source(item["source"]),
            item["page"]
        )
        for item in validation["citations"]
        if item["valid"]
    }

    def replace_invalid(match):

        source = match.group("source").strip()
        page_value = match.group("page")
        page = int(page_value) if page_value else None

        citation_key = (
            normalize_source(source),
            page
        )

        if citation_key in valid_citations:
            return match.group(0)

        logger.warning(
            "Removing unsupported citation: %s",
            match.group(0)
        )

        return ""

    cleaned_answer = CITATION_PATTERN.sub(
        replace_invalid,
        answer
    )

    if not extract_citations(cleaned_answer):
        return "I don't have information on that."

    return cleaned_answer.strip()
