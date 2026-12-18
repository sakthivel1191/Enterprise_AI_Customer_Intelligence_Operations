
import pandas as pd

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import (
    clean_customers,
    clean_sales,
    clean_tickets
)


def test_clean_customers():
    customers, _, _ = load_all_datasets()
    cleaned = clean_customers(customers)

    assert isinstance(cleaned, pd.DataFrame)
    assert not cleaned.empty
    assert len(cleaned) == len(customers)


def test_clean_sales():
    _, sales, _ = load_all_datasets()
    cleaned = clean_sales(sales)

    assert isinstance(cleaned, pd.DataFrame)
    assert not cleaned.empty
    assert len(cleaned) == len(sales)


def test_clean_tickets():
    _, _, tickets = load_all_datasets()
    cleaned = clean_tickets(tickets)

    assert isinstance(cleaned, pd.DataFrame)
    assert not cleaned.empty
    assert len(cleaned) == len(tickets)
