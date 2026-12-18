
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_tickets


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_FOLDER = PROJECT_ROOT / "artifacts" / "transformers"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 20
BATCH_SIZE = 4
EMBEDDING_SIZE = 50
EPOCHS = 10
RANDOM_STATE = 42


class TicketTextDataset(Dataset):

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.labels[index]
        }


class TicketClassifier(nn.Module):

    def __init__(self, vocabulary_size, embedding_size, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_size,
            padding_idx=0
        )

        self.classifier = nn.Linear(
            embedding_size,
            num_classes
        )

    def forward(self, input_ids, attention_mask):
        embeddings = self.embedding(input_ids)

        mask = attention_mask.unsqueeze(-1).float()

        masked_embeddings = embeddings * mask

        pooled = masked_embeddings.sum(dim=1)

        pooled = pooled / mask.sum(dim=1).clamp(min=1)

        return self.classifier(pooled)


def build_vocabulary(texts):
    vocabulary = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for text in texts:
        for token in str(text).lower().split():
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)

    return vocabulary


def encode_texts(texts, vocabulary):
    input_ids = []
    attention_masks = []

    for text in texts:
        tokens = str(text).lower().split()[:MAX_LENGTH]

        ids = [
            vocabulary.get(token, vocabulary["<UNK>"])
            for token in tokens
        ]

        mask = [1] * len(ids)

        padding_length = MAX_LENGTH - len(ids)

        ids += [vocabulary["<PAD>"]] * padding_length
        mask += [0] * padding_length

        input_ids.append(ids)
        attention_masks.append(mask)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long)
    }


def create_dataloader(texts, labels, vocabulary, shuffle=False):
    encodings = encode_texts(texts, vocabulary)

    dataset = TicketTextDataset(
        encodings,
        labels
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None
    )


def evaluate_model(model, dataloader):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_batch = batch["input_ids"].to(DEVICE)
            mask_batch = batch["attention_mask"].to(DEVICE)

            labels_batch = batch["labels"]

            predictions = model(
                input_batch,
                mask_batch
            )

            predicted_labels = torch.argmax(
                predictions,
                dim=1
            )

            all_predictions.extend(
                predicted_labels.cpu().numpy()
            )

            all_labels.extend(
                labels_batch.numpy()
            )

    if not all_labels:
        raise ValueError("Evaluation dataset is empty")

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

    return accuracy, macro_f1


def train_model(tickets):
    if not isinstance(tickets, pd.DataFrame):
        raise TypeError("Tickets must be a pandas DataFrame")

    required_columns = ["ticket_text", "category"]
    missing_columns = set(required_columns) - set(tickets.columns)

    if missing_columns:
        raise ValueError(
            f"Tickets dataset is missing columns: {sorted(missing_columns)}"
        )

    tickets = tickets.dropna(
        subset=required_columns
    ).copy()

    tickets["ticket_text"] = (
        tickets["ticket_text"].astype(str).str.strip()
    )

    tickets["category"] = (
        tickets["category"].astype(str).str.strip()
    )

    tickets = tickets[
        (tickets["ticket_text"] != "") &
        (tickets["category"] != "")
    ]

    if tickets.empty:
        raise ValueError("No valid tickets available for training")

    category_counts = tickets["category"].value_counts()

    if len(category_counts) < 2:
        raise ValueError("At least two ticket categories are required")

    if category_counts.min() < 4:
        raise ValueError(
            "Each category needs at least four tickets for stratified splitting"
        )

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)

    texts = tickets["ticket_text"].tolist()

    categories = sorted(tickets["category"].unique())

    category_to_id = {
        category: index
        for index, category in enumerate(categories)
    }

    labels = [
        category_to_id[category]
        for category in tickets["category"]
    ]

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts,
        labels,
        test_size=0.3,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    vocabulary = build_vocabulary(X_train)

    train_loader = create_dataloader(
        X_train,
        y_train,
        vocabulary,
        shuffle=True
    )

    validation_loader = create_dataloader(
        X_validation,
        y_validation,
        vocabulary
    )

    test_loader = create_dataloader(
        X_test,
        y_test,
        vocabulary
    )

    model = TicketClassifier(
        vocabulary_size=len(vocabulary),
        embedding_size=EMBEDDING_SIZE,
        num_classes=len(categories)
    ).to(DEVICE)

    optimizer = AdamW(
        model.parameters(),
        lr=0.001
    )

    loss_function = nn.CrossEntropyLoss()

    best_validation_f1 = -1
    best_model_state = None

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        total_batches = 0

        for batch in train_loader:
            input_batch = batch["input_ids"].to(DEVICE)
            mask_batch = batch["attention_mask"].to(DEVICE)
            labels_batch = batch["labels"].to(DEVICE)

            optimizer.zero_grad()

            predictions = model(
                input_batch,
                mask_batch
            )

            loss = loss_function(
                predictions,
                labels_batch
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        if total_batches == 0:
            raise RuntimeError("Training DataLoader is empty")

        average_loss = total_loss / total_batches

        validation_accuracy, validation_f1 = evaluate_model(
            model,
            validation_loader
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.4f} | "
            f"Validation Macro F1: {validation_f1:.4f}"
        )

        if validation_f1 > best_validation_f1:
            best_validation_f1 = validation_f1
            best_model_state = copy.deepcopy(model.state_dict())

    if best_model_state is None:
        raise RuntimeError("PyTorch training did not produce a valid model")

    model.load_state_dict(best_model_state)

    test_accuracy, test_f1 = evaluate_model(
        model,
        test_loader
    )

    print("\nPYTORCH CLASSIFICATION RESULTS")
    print("Test Accuracy:", test_accuracy)
    print("Test Macro F1:", test_f1)
    print("Best Validation Macro F1:", best_validation_f1)

    CHECKPOINT_FOLDER.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        CHECKPOINT_FOLDER / "ticket_pytorch_checkpoint.pth"
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "vocabulary": vocabulary,
        "categories": categories,
        "category_to_id": category_to_id,
        "max_length": MAX_LENGTH,
        "embedding_size": EMBEDDING_SIZE,
        "num_classes": len(categories)
    }, checkpoint_path)

    print("\nPyTorch checkpoint saved:", checkpoint_path)

    return model


if __name__ == "__main__":
    customers, sales, tickets = load_all_datasets()

    tickets = clean_tickets(tickets)

    model = train_model(tickets)

    print("\nPyTorch training completed successfully")
    print("Device:", DEVICE)
