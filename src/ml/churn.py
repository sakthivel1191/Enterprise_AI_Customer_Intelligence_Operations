
from pathlib import Path

import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_customers
from src.ml.preprocessing import (
    prepare_churn_data,
    create_preprocessor,
    split_churn_data
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FOLDER = PROJECT_ROOT / "artifacts" / "churn"


def train_churn_models():
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    customers, sales, tickets = load_all_datasets()
    customers = clean_customers(customers)

    X, y, numeric_features, categorical_features = (
        prepare_churn_data(customers)
    )

    X_train, X_test, y_train, y_test = split_churn_data(X, y)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        pipeline = Pipeline([
            (
                "preprocessor",
                create_preprocessor(
                    numeric_features,
                    categorical_features
                )
            ),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        if not hasattr(pipeline, "predict_proba"):
            raise RuntimeError(
                f"{name} does not support probability predictions"
            )

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        results[name] = {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "f1_score": float(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),
            "roc_auc": float(
                roc_auc_score(y_test, probabilities)
            ),
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["No Churn", "Churn"],
                zero_division=0
            )
        }

        trained_models[name] = pipeline

        filename = name.lower().replace(" ", "_") + ".joblib"

        joblib.dump(
            pipeline,
            MODEL_FOLDER / filename
        )

    return results, trained_models


if __name__ == "__main__":
    results, trained_models = train_churn_models()

    for name, metrics in results.items():
        print("\nMODEL:", name)
        print("Accuracy:", metrics["accuracy"])
        print("F1 Score:", metrics["f1_score"])
        print("ROC-AUC:", metrics["roc_auc"])
        print("Confusion Matrix:", metrics["confusion_matrix"])
        print("Classification Report:")
        print(metrics["classification_report"])

    print("\nAll churn models trained successfully")
