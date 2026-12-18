
from pathlib import Path

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import (
    clean_customers,
    clean_sales,
    clean_tickets
)
from src.analytics.visualizations import create_all_charts


def test_create_all_charts():
    customers, sales, tickets = load_all_datasets()

    customers = clean_customers(customers)
    sales = clean_sales(sales)
    tickets = clean_tickets(tickets)

    charts = create_all_charts(customers, sales, tickets)

    assert isinstance(charts, list)
    assert len(charts) >= 5

    for chart in charts:
        assert isinstance(chart, Path)
        assert chart.exists()
        assert chart.is_file()
        assert chart.stat().st_size > 0
