
import pandas as pd

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import clean_customers
from src.ml.preprocessing import (
    prepare_churn_data,
    create_preprocessor,
    split_churn_data
)


def get_churn_data():
    customers, _, _ = load_all_datasets()
    customers = clean_customers(customers)

    return prepare_churn_data(customers)


def test_prepare_churn_data():
    X, y, numeric_features, categorical_features = get_churn_data()

    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert not X.empty
    assert len(X) == len(y)
    assert y.notna().all()
    assert numeric_features
    assert categorical_features


def test_churn_data_split():
    X, y, _, _ = get_churn_data()

    X_train, X_test, y_train, y_test = split_churn_data(X, y)

    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert not X_train.empty
    assert not X_test.empty


def test_preprocessor():
    X, y, numeric_features, categorical_features = get_churn_data()

    X_train, X_test, _, _ = split_churn_data(X, y)

    preprocessor = create_preprocessor(
        numeric_features,
        categorical_features
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    assert X_train_processed.shape[0] == len(X_train)
    assert X_test_processed.shape[0] == len(X_test)
    assert X_train_processed.shape[1] == X_test_processed.shape[1]
