
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_customers


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FOLDER = PROJECT_ROOT / "artifacts" / "segmentation"
REPORT_FOLDER = PROJECT_ROOT / "reports" / "ml"

FEATURE_COLUMNS = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges"
]


def train_customer_segmentation():
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
    REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

    customers, sales, tickets = load_all_datasets()
    customers = clean_customers(customers)

    if customers.empty:
        raise ValueError("No valid customers available for segmentation")

    if "customer_id" not in customers.columns:
        raise ValueError("Customer dataset is missing customer_id")

    if customers["customer_id"].duplicated().any():
        raise ValueError("Customer IDs must be unique")

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in customers.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Customer dataset is missing columns: {missing_columns}"
        )

    features = customers[FEATURE_COLUMNS].copy()

    for column in FEATURE_COLUMNS:
        features[column] = pd.to_numeric(
            features[column],
            errors="coerce"
        )

    features.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    if features.isna().all().any():
        invalid_columns = features.columns[
            features.isna().all()
        ].tolist()

        raise ValueError(
            f"These feature columns contain no valid numeric values: "
            f"{invalid_columns}"
        )

    if len(features) < 3:
        raise ValueError(
            "Customer segmentation requires at least 3 valid customers"
        )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    X_scaled = pipeline.fit_transform(features)

    if not np.isfinite(X_scaled).all():
        raise ValueError(
            "Processed customer features contain invalid values"
        )

    unique_profiles = len(np.unique(X_scaled, axis=0))

    max_clusters = min(
        8,
        len(customers) - 1,
        unique_profiles
    )

    if max_clusters < 2:
        raise ValueError(
            "At least two distinct customer profiles are required"
        )

    cluster_values = []
    inertia_values = []
    silhouette_values = []

    for k in range(2, max_clusters + 1):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        if len(np.unique(labels)) < 2:
            continue

        if len(np.unique(labels)) >= len(X_scaled):
            continue

        score = silhouette_score(
            X_scaled,
            labels
        )

        cluster_values.append(k)
        inertia_values.append(float(model.inertia_))
        silhouette_values.append(float(score))

    if not cluster_values:
        raise ValueError(
            "Unable to calculate valid clustering scores"
        )

    best_index = int(np.argmax(silhouette_values))
    best_k = cluster_values[best_index]
    best_score = silhouette_values[best_index]

    best_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    clusters = best_model.fit_predict(X_scaled)

    result = customers.copy()
    result["customer_segment"] = clusters

    joblib.dump(
        pipeline,
        MODEL_FOLDER / "segmentation_preprocessor.joblib"
    )

    joblib.dump(
        best_model,
        MODEL_FOLDER / "kmeans_model.joblib"
    )

    result.to_csv(
        REPORT_FOLDER / "customer_segments.csv",
        index=False
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        cluster_values,
        inertia_values,
        marker="o"
    )
    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.xticks(cluster_values)
    plt.tight_layout()
    plt.savefig(
        REPORT_FOLDER / "kmeans_elbow.png",
        dpi=150
    )
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(
        cluster_values,
        silhouette_values,
        marker="o"
    )
    plt.title("K-Means Silhouette Scores")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.xticks(cluster_values)
    plt.tight_layout()
    plt.savefig(
        REPORT_FOLDER / "kmeans_silhouette.png",
        dpi=150
    )
    plt.close()

    return result, best_k, best_score


if __name__ == "__main__":
    customers, best_k, score = train_customer_segmentation()

    print("Number of clusters:", best_k)
    print("Silhouette Score:", score)

    print("\nCustomer segments:")

    print(
        customers[
            ["customer_id", "customer_segment"]
        ]
    )

    print("\nCustomer segmentation completed successfully")
