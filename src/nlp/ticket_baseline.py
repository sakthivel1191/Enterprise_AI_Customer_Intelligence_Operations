
import json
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
    classification_report,
    confusion_matrix
)

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_tickets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FOLDER = PROJECT_ROOT / "artifacts" / "ticket"
DATA_FOLDER = PROJECT_ROOT / "data" / "raw"
SPLIT_PATH = MODEL_FOLDER / "ticket_splits.json"

RANDOM_STATE = 42


def load_ticket_data():
    customers, sales, original_tickets = load_all_datasets()

    synthetic_path = DATA_FOLDER / "tickets_synthetic.csv"

    if not synthetic_path.is_file():
        raise FileNotFoundError(
            f"Synthetic ticket dataset not found: {synthetic_path}"
        )

    synthetic_tickets = pd.read_csv(synthetic_path)

    original_tickets = clean_tickets(original_tickets)
    synthetic_tickets = clean_tickets(synthetic_tickets)

    original_tickets["dataset_source"] = "original"
    synthetic_tickets["dataset_source"] = "synthetic"

    tickets = pd.concat(
        [original_tickets, synthetic_tickets],
        ignore_index=True
    )

    tickets = tickets.drop_duplicates(
        subset=["ticket_id"],
        keep="first"
    ).reset_index(drop=True)

    required_columns = [
        "ticket_id",
        "ticket_text",
        "category",
        "priority",
        "dataset_source"
    ]

    missing_columns = set(required_columns) - set(tickets.columns)

    if missing_columns:
        raise ValueError(
            f"Tickets dataset is missing columns: {sorted(missing_columns)}"
        )

    if tickets["ticket_id"].duplicated().any():
        raise ValueError("Duplicate ticket IDs found.")

    if tickets[required_columns].isna().any().any():
        raise ValueError("Missing values found in ticket data.")

    return tickets


def create_ticket_splits(tickets):
    if len(tickets) < 10:
        raise ValueError("At least 10 tickets are required.")

    category_counts = tickets["category"].value_counts()

    if category_counts.min() < 3:
        raise ValueError(
            "Each category needs at least three records for splitting."
        )

    train_validation, test = train_test_split(
        tickets,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=tickets["category"]
    )

    train, validation = train_test_split(
        train_validation,
        test_size=(0.15 / 0.85),
        random_state=RANDOM_STATE,
        stratify=train_validation["category"]
    )

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    split_ids = {
        name: dataframe["ticket_id"].astype(int).tolist()
        for name, dataframe in splits.items()
    }

    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(SPLIT_PATH, "w", encoding="utf-8") as file:
        json.dump(split_ids, file, indent=4)

    return splits


def create_classifier(
    C=1.0,
    ngram_range=(1, 2),
    class_weight=None
):
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=ngram_range,
                max_features=5000
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=C,
                class_weight=class_weight,
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        )
    ])


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=model.classes_
        ).tolist(),
        "classes": model.classes_.tolist()
    }


def select_priority_model(X_train, y_train, X_validation, y_validation):
    configurations = []

    for ngram_range in [(1, 1), (1, 2)]:
        for C in [0.1, 1.0, 10.0]:
            for class_weight in [None, "balanced"]:
                configurations.append({
                    "ngram_range": ngram_range,
                    "C": C,
                    "class_weight": class_weight
                })

    best_model = None
    best_score = -1.0
    best_configuration = None
    validation_results = []

    for configuration in configurations:
        model = create_classifier(
            C=configuration["C"],
            ngram_range=configuration["ngram_range"],
            class_weight=configuration["class_weight"]
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        validation_macro_f1 = float(
            f1_score(
                y_validation,
                predictions,
                average="macro",
                zero_division=0
            )
        )

        validation_accuracy = float(
            accuracy_score(y_validation, predictions)
        )

        result = {
            "configuration": {
                **configuration,
                "ngram_range": list(configuration["ngram_range"])
            },
            "validation_accuracy": validation_accuracy,
            "validation_macro_f1": validation_macro_f1
        }

        validation_results.append(result)

        print(
            f"Priority configuration: {configuration} | "
            f"Validation Macro F1: {validation_macro_f1:.4f}"
        )

        if validation_macro_f1 > best_score:
            best_score = validation_macro_f1
            best_model = model
            best_configuration = configuration.copy()

    if best_model is None:
        raise RuntimeError("Priority model selection failed.")

    return (
        best_model,
        best_configuration,
        best_score,
        validation_results
    )


def train_ticket_classifier():
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    tickets = load_ticket_data()
    splits = create_ticket_splits(tickets)

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    X_train = train["ticket_text"].astype(str)
    X_validation = validation["ticket_text"].astype(str)
    X_test = test["ticket_text"].astype(str)

    category_train = train["category"].astype(str)
    category_test = test["category"].astype(str)

    priority_train = train["priority"].astype(str)
    priority_validation = validation["priority"].astype(str)
    priority_test = test["priority"].astype(str)

    category_model = create_classifier()

    category_model.fit(
        X_train,
        category_train
    )

    category_results = evaluate_model(
        category_model,
        X_test,
        category_test
    )

    (
        priority_model,
        priority_configuration,
        priority_validation_f1,
        priority_validation_results
    ) = select_priority_model(
        X_train,
        priority_train,
        X_validation,
        priority_validation
    )

    priority_results = evaluate_model(
        priority_model,
        X_test,
        priority_test
    )

    joblib.dump(
        category_model,
        MODEL_FOLDER / "category_classifier.joblib"
    )

    joblib.dump(
        priority_model,
        MODEL_FOLDER / "priority_classifier.joblib"
    )

    results = {
        "dataset": {
            "total_records": len(tickets),
            "original_records": int(
                (tickets["dataset_source"] == "original").sum()
            ),
            "synthetic_records": int(
                (tickets["dataset_source"] == "synthetic").sum()
            ),
            "train_records": len(train),
            "validation_records": len(validation),
            "test_records": len(test)
        },
        "category": category_results,
        "priority": {
            **priority_results,
            "selected_configuration": {
                **priority_configuration,
                "ngram_range": list(
                    priority_configuration["ngram_range"]
                )
            },
            "validation_macro_f1": priority_validation_f1,
            "validation_candidates": priority_validation_results
        }
    }

    report_path = (
        PROJECT_ROOT / "reports" / "nlp" / "ticket_baseline_results.json"
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    return results


if __name__ == "__main__":
    results = train_ticket_classifier()

    print("\nDATASET SUMMARY")
    print(json.dumps(results["dataset"], indent=4))

    for task in ["category", "priority"]:
        metrics = results[task]

        print(f"\nTASK: {task.upper()}")
        print("Accuracy:", metrics["accuracy"])
        print("Macro F1:", metrics["macro_f1"])
        print(metrics["classification_report"])
        print("Confusion Matrix:", metrics["confusion_matrix"])

        if task == "priority":
            print(
                "Selected Configuration:",
                metrics["selected_configuration"]
            )
            print(
                "Validation Macro F1:",
                metrics["validation_macro_f1"]
            )

    print("\nTicket classification completed successfully.")
