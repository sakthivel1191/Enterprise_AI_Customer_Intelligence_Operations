
import pandas as pd
from textblob import TextBlob

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_tickets


def analyze_sentiment(text):
    if not isinstance(text, str) or not text.strip():
        return {
            "polarity": 0.0,
            "sentiment": "Neutral"
        }

    polarity = float(TextBlob(text).sentiment.polarity)

    if polarity > 0.1:
        sentiment = "Positive"
    elif polarity < -0.1:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {
        "polarity": round(polarity, 3),
        "sentiment": sentiment
    }


def analyze_ticket_sentiments(tickets):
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
        sentiment_result = analyze_sentiment(row["ticket_text"])

        ticket_id = row["ticket_id"]

        if pd.isna(ticket_id):
            ticket_id = None
        elif isinstance(ticket_id, (int, float)):
            ticket_id = int(ticket_id)

        results.append({
            "ticket_id": ticket_id,
            "ticket_text": str(row["ticket_text"]),
            **sentiment_result
        })

    return results


if __name__ == "__main__":
    customers, sales, tickets = load_all_datasets()
    tickets = clean_tickets(tickets)

    results = analyze_ticket_sentiments(tickets)

    for result in results:
        print(result)
