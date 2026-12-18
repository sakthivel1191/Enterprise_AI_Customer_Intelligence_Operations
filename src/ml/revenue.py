
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_customers, clean_sales


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FOLDER = PROJECT_ROOT / "artifacts" / "revenue"

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "tenure_years",
    "tenure_monthly_interaction",
    "log_total_charges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "city"
]


def prepare_revenue_data(customers, sales):
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("customers must be a pandas DataFrame")

    if not isinstance(sales, pd.DataFrame):
        raise TypeError("sales must be a pandas DataFrame")

    customer_columns = [
        "customer_id",
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "gender",
        "city"
    ]

    sales_columns = [
        "customer_id",
        "quantity",
        "unit_price"
    ]

    missing_customer_columns = (
        set(customer_columns) - set(customers.columns)
    )

    missing_sales_columns = (
        set(sales_columns) - set(sales.columns)
    )

    if missing_customer_columns:
        raise ValueError(
            f"Missing customer columns: {sorted(missing_customer_columns)}"
        )

    if missing_sales_columns:
        raise ValueError(
            f"Missing sales columns: {sorted(missing_sales_columns)}"
        )

    if customers.empty or sales.empty:
        raise ValueError("Customer and sales datasets cannot be empty")

    if customers["customer_id"].isna().any():
        raise ValueError("Customer IDs cannot contain missing values")

    if customers["customer_id"].duplicated().any():
        raise ValueError("Customer IDs must be unique")

    sales = sales.copy()
    customers = customers.copy()

    sales["quantity"] = pd.to_numeric(
        sales["quantity"],
        errors="coerce"
    )

    sales["unit_price"] = pd.to_numeric(
        sales["unit_price"],
        errors="coerce"
    )

    if sales[["quantity", "unit_price"]].isna().any().any():
        raise ValueError("Sales contain invalid quantity or unit price")

    if (sales["quantity"] < 0).any():
        raise ValueError("Sales quantity cannot be negative")

    if (sales["unit_price"] < 0).any():
        raise ValueError("Sales unit price cannot be negative")

    sales["revenue"] = sales["quantity"] * sales["unit_price"]

    if not np.isfinite(sales["revenue"]).all():
        raise ValueError("Sales revenue contains invalid values")

    customer_revenue = (
        sales.groupby("customer_id")["revenue"]
        .sum()
        .reset_index()
    )

    data = customers.merge(
        customer_revenue,
        on="customer_id",
        how="left",
        validate="one_to_one"
    )

    data["revenue"] = data["revenue"].fillna(0)

    numeric_columns = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["tenure_years"] = data["tenure_months"] / 12

    data["tenure_monthly_interaction"] = (
        data["tenure_months"] * data["monthly_charges"]
    )

    data["log_total_charges"] = np.log1p(
        data["total_charges"].clip(lower=0)
    )

    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    X = data[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ].copy()

    y = data["revenue"].astype(float)

    if not np.isfinite(y).all():
        raise ValueError("Revenue target contains invalid values")

    if y.nunique() < 2:
        raise ValueError(
            "Revenue target must contain at least two different values"
        )

    return (
        X,
        y,
        NUMERIC_FEATURES.copy(),
        CATEGORICAL_FEATURES.copy()
    )


def create_revenue_preprocessor(
    numeric_features,
    categorical_features
):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])


def train_revenue_models():
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    customers, sales, tickets = load_all_datasets()

    customers = clean_customers(customers)
    sales = clean_sales(sales)

    X, y, numeric_features, categorical_features = (
        prepare_revenue_data(customers, sales)
    )

    if len(X) < 5:
        raise ValueError(
            "At least five customers are required for training"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(
            alpha=0.1,
            max_iter=10000
        )
    }

    results = {}

    for name, model in models.items():
        pipeline = Pipeline([
            (
                "preprocessor",
                create_revenue_preprocessor(
                    numeric_features,
                    categorical_features
                )
            ),
            ("regressor", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results[name] = {
            "mae": float(
                mean_absolute_error(y_test, predictions)
            ),
            "rmse": float(
                np.sqrt(mean_squared_error(y_test, predictions))
            ),
            "r2": float(
                r2_score(y_test, predictions)
            )
        }

        filename = name.lower().replace(" ", "_") + ".joblib"

        joblib.dump(
            pipeline,
            MODEL_FOLDER / filename
        )

    return results


if __name__ == "__main__":
    results = train_revenue_models()

    for name, metrics in results.items():
        print("\nMODEL:", name)
        print("MAE:", metrics["mae"])
        print("RMSE:", metrics["rmse"])
        print("R2 Score:", metrics["r2"])

    print("\nRevenue prediction models trained successfully")
        