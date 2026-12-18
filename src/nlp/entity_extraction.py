
import spacy
import pandas as pd

from functools import lru_cache

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_tickets


TARGET_LABELS = {
    "PERSON",
    "DATE",
    "MONEY",
    "ORG",
    "GPE"
}


@lru_cache(maxsize=1)
def get_nlp():
    try:
        return spacy.load("en_core_web_sm")

    except OSError as error:
        raise RuntimeError(
            "spaCy English model is not installed. "
            "Run this command in your terminal: "
            "python -m spacy download en_core_web_sm"
        ) from error


def extract_entities(text):
    if not isinstance(text, str) or not text.strip():
        return []

    nlp = get_nlp()
    doc = nlp(text)

    entities = []

    for entity in doc.ents:
        if entity.label_ in TARGET_LABELS:
            entities.append({
                "text": entity.text,
                "label": entity.label_
            })

    return entities


def extract_ticket_entities(tickets):
    if not isinstance(tickets, pd.DataFrame):
        raise TypeError("Tickets must be a pandas DataFrame")

    required_columns = ["ticket_id", "ticket_text"]
    missing_columns = set(required_columns) - set(tickets.columns)

    if missing_columns:
        raise ValueError(
            f"Tickets dataset is missing columns: {sorted(missing_columns)}"
        )

    results = []

    for _, row in tickets.iterrows():
        ticket_id = row["ticket_id"]

        if pd.isna(ticket_id):
            ticket_id = None
        elif isinstance(ticket_id, (int, float)):
            ticket_id = int(ticket_id)

        results.append({
            "ticket_id": ticket_id,
            "entities": extract_entities(row["ticket_text"])
        })

    return results


if __name__ == "__main__":
    customers, sales, tickets = load_all_datasets()
    tickets = clean_tickets(tickets)

    results = extract_ticket_entities(tickets)

    for result in results:
        print(result)
