
import pandas as pd

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import (
    clean_customers,
    clean_sales,
    clean_tickets
)
from src.ingestion.merging import (
    merge_customers_sales,
    merge_customers_tickets,
    merge_all_datasets,
    calculate_sales_revenue
)


def get_cleaned_datasets():
    customers, sales, tickets = load_all_datasets()

    return (
        clean_customers(customers),
        clean_sales(sales),
        clean_tickets(tickets)
    )


def test_customer_sales_joins():
    customers, sales, _ = get_cleaned_datasets()

    inner_data = merge_customers_sales(customers, sales, "inner")
    left_data = merge_customers_sales(customers, sales, "left")
    outer_data = merge_customers_sales(customers, sales, "outer")

    assert isinstance(inner_data, pd.DataFrame)
    assert isinstance(left_data, pd.DataFrame)
    assert isinstance(outer_data, pd.DataFrame)

    assert len(inner_data) <= len(left_data)
    assert len(inner_data) <= len(outer_data)


def test_customer_ticket_merge():
    customers, _, tickets = get_cleaned_datasets()

    result = merge_customers_tickets(customers, tickets)

    assert isinstance(result, pd.DataFrame)
    assert not result.empty


def test_complete_dataset_merge():
    customers, sales, tickets = get_cleaned_datasets()

    result = merge_all_datasets(customers, sales, tickets)

    assert isinstance(result, pd.DataFrame)
    assert not result.empty


def test_sales_revenue_calculation():
    _, sales, _ = get_cleaned_datasets()

    result = calculate_sales_revenue(sales)

    assert isinstance(result, pd.DataFrame)
    assert "revenue" in result.columns
    assert result["revenue"].notna().all()
    assert (result["revenue"] >= 0).all()
