
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_tickets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FOLDER = PROJECT_ROOT / "artifacts" / "ticket"


def assign_intent(text):
    text = str(text).lower()

    if any(word in text for word in ["log in", "login", "password"]):
        return "Login Issue"

    if any(word in text for word in ["payment", "bill", "invoice", "charge", "refund"]):
        return "Payment Issue"

    if any(word in text for word in ["order", "delivery", "package", "arrived"]):
        return "Delivery Issue"

    if any(word in text for word in ["cancel", "cancellation", "terminate", "stop automatic"]):
        return "Cancellation"

    if any(word in text for word in ["crashing", "error", "wifi", "slowly", "application", "website"]):
        return "Technical Issue"

    if any(word in text for word in ["email", "phone number", "account"]):
        return "Account Update"

    return "General Inquiry"


def train_intent_model(tickets):
    if not isinstance(tickets, pd.DataFrame):
        raise TypeError("Tickets must be a pandas DataFrame")

    if "ticket_text" not in tickets.columns:
        raise ValueError("Tickets dataset must contain ticket_text")

    tickets = tickets.copy()
    tickets["ticket_text"] = tickets["ticket_text"].fillna("").astype(str).str.strip()
    tickets = tickets[tickets["ticket_text"] != ""]

    if len(tickets) < 4:
        raise ValueError("At least four valid tickets are required")

    tickets["intent"] = tickets["ticket_text"].apply(assign_intent)

    X = tickets["ticket_text"]
    y = tickets["intent"]

    if y.nunique() < 2:
        raise ValueError("At least two different intents are required")

    if y.value_counts().min() < 2:
        raise ValueError(
            "Each intent needs at least two examples for stratified splitting"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000
            )
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\nINTENT CLASSIFICATION RESULTS")
    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_FOLDER / "intent_classifier.joblib"
    joblib.dump(model, model_path)

    print("Intent model saved:", model_path)

    return model


def predict_intent(text, model):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text must be a non-empty string")

    if not hasattr(model, "predict_proba"):
        raise TypeError("Model must support probability predictions")

    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    confidence = max(probabilities)

    return {
        "ticket_text": text,
        "predicted_intent": prediction,
        "confidence": round(float(confidence), 4)
    }


if __name__ == "__main__":
    customers, sales, tickets = load_all_datasets()
    tickets = clean_tickets(tickets)

    model = train_intent_model(tickets)

    print("\nTESTING NEW TICKETS")

    test_messages = [
        "I forgot my password and cannot log in",
        "My payment was deducted twice",
        "My delivery package is missing",
        "I want to cancel my subscription",
        "My application keeps crashing"
    ]

    for message in test_messages:
        result = predict_intent(message, model)
        print(result)
