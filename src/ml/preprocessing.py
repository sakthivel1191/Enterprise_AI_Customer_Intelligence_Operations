
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "tenure_years",
    "tenure_monthly_interaction",
    "log_total_charges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "city"
]


def validate_customer_data(customers):
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("customers must be a pandas DataFrame")

    if customers.empty:
        raise ValueError("Customer dataset cannot be empty")

    required_columns = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "gender",
        "city"
    ]

    missing_columns = set(required_columns) - set(customers.columns)

    if missing_columns:
        raise ValueError(
            f"Customer data is missing columns: {sorted(missing_columns)}"
        )

    if (
        "customer_id" in customers.columns
        and customers["customer_id"].duplicated().any()
    ):
        raise ValueError("Customer dataset contains duplicate IDs")


def create_customer_features(customers):
    validate_customer_data(customers)

    df = customers.copy()

    numeric_columns = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["tenure_years"] = df["tenure_months"] / 12

    df["tenure_monthly_interaction"] = (
        df["tenure_months"] * df["monthly_charges"]
    )

    df["log_total_charges"] = np.log1p(
        df["total_charges"].clip(lower=0)
    )

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    return df


def prepare_churn_data(customers):
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("customers must be a pandas DataFrame")

    if "churn" not in customers.columns:
        raise ValueError("Training data must contain a churn target column")

    df = create_customer_features(customers)

    churn = df["churn"].astype("string").str.strip()

    y = churn.map({
        "No": 0,
        "Yes": 1
    })

    if y.isna().any():
        invalid_labels = churn[y.isna()].dropna().unique().tolist()

        raise ValueError(
            f"Invalid or missing churn labels found: {invalid_labels}"
        )

    if y.nunique() != 2:
        raise ValueError("Churn dataset must contain both Yes and No labels")

    X = df.drop(
        columns=[
            "customer_id",
            "name",
            "churn"
        ],
        errors="ignore"
    )

    missing_features = (
        set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) - set(X.columns)
    )

    if missing_features:
        raise ValueError(
            f"Missing model features: {sorted(missing_features)}"
        )

    y = y.astype(int)

    return (
        X,
        y,
        NUMERIC_FEATURES.copy(),
        CATEGORICAL_FEATURES.copy()
    )


def create_preprocessor(numeric_features, categorical_features):
    if not numeric_features and not categorical_features:
        raise ValueError("At least one feature column is required")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(transformers)


def split_churn_data(X, y):
    if len(X) != len(y):
        raise ValueError("Feature and target row counts do not match")

    if len(X) < 4:
        raise ValueError("At least four records are required for splitting")

    if y.nunique() != 2:
        raise ValueError("Stratified splitting requires two target classes")

    class_counts = y.value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "Each churn class must contain at least two records"
        )

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
