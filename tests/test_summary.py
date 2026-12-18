
import pandas as pd

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import (
    clean_customers,
    clean_sales,
    clean_tickets
)
from src.analytics.summary import generate_summary


def get_summary():
    customers, sales, tickets = load_all_datasets()

    customers = clean_customers(customers)
    sales = clean_sales(sales)
    tickets = clean_tickets(tickets)

    return generate_summary(customers, sales, tickets)


def test_summary_structure():
    result = get_summary()

    assert isinstance(result, dict)
    assert "summary" in result
    assert "revenue_by_product" in result
    assert "quantity_by_product" in result
    assert "tickets_by_category" in result
    assert "tickets_by_priority" in result


def test_summary_values():
    result = get_summary()

    assert isinstance(result["summary"], dict)
    assert result["summary"]

    for key in (
        "revenue_by_product",
        "quantity_by_product",
        "tickets_by_category",
        "tickets_by_priority"
    ):
        assert isinstance(result[key], pd.Series)
        assert not result[key].empty


def test_summary_has_valid_numeric_results():
    result = get_summary()

    assert all(
        pd.notna(value)
        for value in result["summary"].values()
        if isinstance(value, (int, float))
    )

    assert result["revenue_by_product"].notna().all()
    assert result["quantity_by_product"].notna().all()
