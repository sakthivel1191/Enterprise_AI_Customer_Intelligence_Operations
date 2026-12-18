
from pathlib import Path
import re

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from torch.utils.data import TensorDataset, DataLoader

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_tickets


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FOLDER = PROJECT_ROOT / "artifacts" / "ticket"

EMBEDDING_SIZE = 50
WINDOW_SIZE = 2
EPOCHS = 100
BATCH_SIZE = 64
RANDOM_STATE = 42


def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", str(text).lower())


def create_training_data(sentences, word_to_index, window_size=WINDOW_SIZE):
    if window_size < 1:
        raise ValueError("Window size must be at least 1")

    training_pairs = []

    for sentence in sentences:
        for index, target_word in enumerate(sentence):
            start = max(0, index - window_size)
            end = min(len(sentence), index + window_size + 1)

            for context_index in range(start, end):
                if context_index != index:
                    context_word = sentence[context_index]

                    training_pairs.append((
                        word_to_index[target_word],
                        word_to_index[context_word]
                    ))

    return training_pairs


class SkipGramModel(nn.Module):

    def __init__(self, vocabulary_size, embedding_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_size
        )

        self.output = nn.Linear(
            embedding_size,
            vocabulary_size
        )

    def forward(self, target):
        embedded = self.embedding(target)
        return self.output(embedded)


def train_word_embeddings(tickets):
    if not isinstance(tickets, pd.DataFrame):
        raise TypeError("Tickets must be a pandas DataFrame")

    if "ticket_text" not in tickets.columns:
        raise ValueError("Tickets dataset must contain ticket_text")

    sentences = [
        tokenize(text)
        for text in tickets["ticket_text"].dropna()
    ]

    sentences = [
        sentence
        for sentence in sentences
        if len(sentence) >= 2
    ]

    if not sentences:
        raise ValueError(
            "Not enough ticket text to train word embeddings"
        )

    vocabulary = sorted({
        word
        for sentence in sentences
        for word in sentence
    })

    if len(vocabulary) < 2:
        raise ValueError(
            "At least two unique words are required for Word2Vec training"
        )

    word_to_index = {
        word: index
        for index, word in enumerate(vocabulary)
    }

    index_to_word = {
        index: word
        for word, index in word_to_index.items()
    }

    training_pairs = create_training_data(
        sentences,
        word_to_index
    )

    if not training_pairs:
        raise ValueError(
            "No Skip-Gram training pairs could be generated"
        )

    targets = torch.tensor(
        [pair[0] for pair in training_pairs],
        dtype=torch.long
    )

    contexts = torch.tensor(
        [pair[1] for pair in training_pairs],
        dtype=torch.long
    )

    dataset = TensorDataset(targets, contexts)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    torch.manual_seed(RANDOM_STATE)

    model = SkipGramModel(
        vocabulary_size=len(vocabulary),
        embedding_size=EMBEDDING_SIZE
    )

    loss_function = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.01
    )

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0
        total_batches = 0

        for target_batch, context_batch in dataloader:
            optimizer.zero_grad()

            predictions = model(target_batch)

            loss = loss_function(
                predictions,
                context_batch
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        if total_batches == 0:
            raise RuntimeError("Word embedding DataLoader is empty")

        average_loss = total_loss / total_batches

        if (epoch + 1) % 20 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS}, "
                f"Loss: {average_loss:.4f}"
            )

    model.eval()

    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_FOLDER / "word2vec_pytorch.pth"

    torch.save({
        "model_state_dict": model.state_dict(),
        "word_to_index": word_to_index,
        "index_to_word": index_to_word,
        "vocabulary_size": len(vocabulary),
        "embedding_size": EMBEDDING_SIZE,
        "window_size": WINDOW_SIZE,
        "epochs": EPOCHS
    }, model_path)

    return model, word_to_index, index_to_word, model_path


def find_similar_words(
    word,
    model,
    word_to_index,
    index_to_word
):
    word = str(word).lower().strip()

    if word not in word_to_index:
        print(f"Word '{word}' is not in the vocabulary")
        return []

    model.eval()

    with torch.no_grad():
        embeddings = model.embedding.weight

        target_index = word_to_index[word]
        target_vector = embeddings[target_index]

        similarities = torch.nn.functional.cosine_similarity(
            target_vector.unsqueeze(0),
            embeddings,
            dim=1
        )

        top_indices = torch.argsort(
            similarities,
            descending=True
        )

    results = []

    for index in top_indices:
        index = index.item()

        if index == target_index:
            continue

        similarity = float(similarities[index].item())

        if not torch.isfinite(similarities[index]):
            continue

        results.append({
            "word": index_to_word[index],
            "similarity": round(similarity, 4)
        })

        if len(results) == 5:
            break

    print(f"\nWords similar to '{word}':")

    for result in results:
        print(
            f"{result['word']}: "
            f"{result['similarity']:.4f}"
        )

    return results


if __name__ == "__main__":
    customers, sales, tickets = load_all_datasets()

    tickets = clean_tickets(tickets)

    model, word_to_index, index_to_word, model_path = (
        train_word_embeddings(tickets)
    )

    print("\nVocabulary size:", len(word_to_index))
    print("Training pairs created successfully")
    print("Model saved:", model_path)

    find_similar_words(
        "account",
        model,
        word_to_index,
        index_to_word
    )
