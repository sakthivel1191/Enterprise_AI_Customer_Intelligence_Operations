
from pathlib import Path
import copy
import json
import random

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)
from torch.optim import AdamW

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_tickets


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FOLDER = PROJECT_ROOT / "artifacts" / "transformers"
CATEGORY_MODEL_FOLDER = MODEL_FOLDER / "ticket_distilbert"
PRIORITY_MODEL_FOLDER = MODEL_FOLDER / "ticket_priority_distilbert"

SPLIT_PATH = PROJECT_ROOT / "artifacts" / "ticket" / "ticket_splits.json"
SYNTHETIC_PATH = PROJECT_ROOT / "data" / "raw" / "tickets_synthetic.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "nlp" / "distilbert_results.json"

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-5
RANDOM_STATE = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed=RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TicketDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):

        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            str(self.texts[index]),
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


def load_ticket_data():

    customers, sales, original_tickets = load_all_datasets()

    if not SYNTHETIC_PATH.is_file():
        raise FileNotFoundError(
            f"Synthetic dataset not found: {SYNTHETIC_PATH}"
        )

    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(
            f"Ticket split file not found: {SPLIT_PATH}"
        )

    synthetic_tickets = pd.read_csv(SYNTHETIC_PATH)

    original_tickets = clean_tickets(original_tickets)
    synthetic_tickets = clean_tickets(synthetic_tickets)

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
        "priority"
    ]

    missing_columns = (
        set(required_columns) - set(tickets.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing ticket columns: {sorted(missing_columns)}"
        )

    if tickets[required_columns].isna().any().any():
        raise ValueError("Ticket dataset contains missing values.")

    if tickets["ticket_id"].duplicated().any():
        raise ValueError("Duplicate ticket IDs found.")

    tickets["ticket_id"] = tickets["ticket_id"].astype(int)

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split_ids = json.load(file)

    required_splits = {"train", "validation", "test"}

    if set(split_ids) != required_splits:
        raise ValueError("Invalid ticket split file.")

    all_split_ids = (
        split_ids["train"]
        + split_ids["validation"]
        + split_ids["test"]
    )

    if len(all_split_ids) != len(set(all_split_ids)):
        raise ValueError("Duplicate IDs found across dataset splits.")

    dataset_ids = set(tickets["ticket_id"])

    if set(all_split_ids) != dataset_ids:
        raise ValueError(
            "Ticket split IDs do not match the combined ticket dataset."
        )

    splits = {}

    for split_name, ids in split_ids.items():

        split = tickets[
            tickets["ticket_id"].isin(ids)
        ].copy()

        split = (
            split.set_index("ticket_id")
            .loc[ids]
            .reset_index()
        )

        splits[split_name] = split

    return tickets, splits


def evaluate_model(model, data_loader):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in data_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_labels.extend(
                batch["labels"].numpy().tolist()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1, all_labels, all_predictions


def train_single_classifier(tickets, splits, target_column, model_folder):

    set_seed()

    label_encoder = LabelEncoder()

    label_encoder.fit(
        tickets[target_column].astype(str)
    )

    def prepare_split(dataframe):

        texts = dataframe["ticket_text"].astype(str).tolist()

        labels = label_encoder.transform(
            dataframe[target_column].astype(str)
        )

        return texts, labels

    X_train, y_train = prepare_split(splits["train"])
    X_validation, y_validation = prepare_split(splits["validation"])
    X_test, y_test = prepare_split(splits["test"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = TicketDataset(
        X_train,
        y_train,
        tokenizer
    )

    validation_dataset = TicketDataset(
        X_validation,
        y_validation,
        tokenizer
    )

    test_dataset = TicketDataset(
        X_test,
        y_test,
        tokenizer
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_encoder.classes_)
    )

    model.config.id2label = {
        index: label
        for index, label in enumerate(label_encoder.classes_)
    }

    model.config.label2id = {
        label: index
        for index, label in enumerate(label_encoder.classes_)
    }

    model.to(DEVICE)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_f1 = -1
    best_model_state = None

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for batch in train_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels_batch = batch["labels"].to(DEVICE)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels_batch
            )

            loss = outputs.loss
            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / max(len(train_loader), 1)

        validation_accuracy, validation_f1, _, _ = (
            evaluate_model(model, validation_loader)
        )

        print(
            f"{target_column.upper()} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.4f} | "
            f"Validation Macro F1: {validation_f1:.4f}"
        )

        if validation_f1 > best_validation_f1:

            best_validation_f1 = validation_f1

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

    if best_model_state is None:
        raise RuntimeError(
            f"{target_column} training did not produce a valid model."
        )

    model.load_state_dict(best_model_state)

    test_accuracy, test_f1, all_labels, all_predictions = (
        evaluate_model(model, test_loader)
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=np.arange(len(label_encoder.classes_))
    )

    results = {
        "task": f"ticket_{target_column}_classification",
        "model": MODEL_NAME,
        "best_validation_macro_f1": float(best_validation_f1),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_f1),
        "test_precision_macro": float(
            precision_score(
                all_labels,
                all_predictions,
                average="macro",
                zero_division=0
            )
        ),
        "test_recall_macro": float(
            recall_score(
                all_labels,
                all_predictions,
                average="macro",
                zero_division=0
            )
        ),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "classes": label_encoder.classes_.tolist()
    }

    model_folder.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(model_folder)
    tokenizer.save_pretrained(model_folder)

    checkpoint_name = (
        "ticket_pytorch_checkpoint.pth"
        if target_column == "category"
        else "ticket_priority_pytorch_checkpoint.pth"
    )

    labels_name = (
        "ticket_labels.npy"
        if target_column == "category"
        else "ticket_priority_labels.npy"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "classes": label_encoder.classes_.tolist(),
            "best_validation_macro_f1": best_validation_f1,
            "test_macro_f1": test_f1,
            "random_state": RANDOM_STATE,
            "target_column": target_column
        },
        MODEL_FOLDER / checkpoint_name
    )

    np.save(
        MODEL_FOLDER / labels_name,
        label_encoder.classes_
    )

    print(f"\n{target_column.upper()} CLASSIFICATION RESULTS")
    print("Test Accuracy:", test_accuracy)
    print("Test Macro F1:", test_f1)
    print("Best Validation Macro F1:", best_validation_f1)

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nModel saved:", model_folder)
    print("Checkpoint saved:", MODEL_FOLDER / checkpoint_name)

    return results


def train_transformer_classifiers(tickets, splits):

    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    category_results = train_single_classifier(
        tickets,
        splits,
        "category",
        CATEGORY_MODEL_FOLDER
    )

    priority_results = train_single_classifier(
        tickets,
        splits,
        "priority",
        PRIORITY_MODEL_FOLDER
    )

    dataset_summary = {
        "total_records": len(tickets),
        "original_records": int(
            len(tickets) - len(
                tickets[tickets["ticket_id"] >= 1001]
            )
        ),
        "synthetic_records": int(
            len(tickets[tickets["ticket_id"] >= 1001])
        ),
        "train_records": len(splits["train"]),
        "validation_records": len(splits["validation"]),
        "test_records": len(splits["test"])
    }

    results = {
        "model": MODEL_NAME,
        "dataset": dataset_summary,
        "category_classification": category_results,
        "priority_classification": priority_results,
        "evaluation_note": (
            "Evaluation uses a combined dataset containing original "
            "and template-generated synthetic tickets. Results are "
            "preliminary and do not establish real-world performance."
        )
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nBOTH DISTILBERT CLASSIFIERS TRAINED")
    print("Category Test Accuracy:", category_results["test_accuracy"])
    print("Category Test Macro F1:", category_results["test_macro_f1"])
    print("Priority Test Accuracy:", priority_results["test_accuracy"])
    print("Priority Test Macro F1:", priority_results["test_macro_f1"])
    print("\nDataset Summary:", dataset_summary)
    print("\nEvaluation report saved:", REPORT_PATH)

    return results


if __name__ == "__main__":

    tickets, splits = load_ticket_data()

    print("Dataset records:", len(tickets))
    print(
        "Split sizes:",
        {name: len(data) for name, data in splits.items()}
    )

    results = train_transformer_classifiers(tickets, splits)

    print("\nTraining completed successfully.")
    print("Device:", DEVICE)
