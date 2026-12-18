
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHART_FOLDER = PROJECT_ROOT / "reports" / "eda"

logger = logging.getLogger(__name__)


def prepare_sales_data(sales):
    required = ["quantity", "unit_price", "sale_date", "product"]

    missing = set(required) - set(sales.columns)

    if missing:
        raise ValueError(
            f"Sales data is missing columns: {sorted(missing)}"
        )

    data = sales.copy()

    data["quantity"] = pd.to_numeric(
        data["quantity"],
        errors="coerce"
    )

    data["unit_price"] = pd.to_numeric(
        data["unit_price"],
        errors="coerce"
    )

    data["sale_date"] = pd.to_datetime(
        data["sale_date"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["quantity", "unit_price", "sale_date", "product"]
    )

    data["revenue"] = data["quantity"] * data["unit_price"]

    return data


def prepare_customer_data(customers):
    required = ["age", "tenure_months", "monthly_charges"]

    missing = set(required) - set(customers.columns)

    if missing:
        raise ValueError(
            f"Customer data is missing columns: {sorted(missing)}"
        )

    data = customers.copy()

    for column in required:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return data


def save_chart(filename):
    CHART_FOLDER.mkdir(parents=True, exist_ok=True)

    chart_path = CHART_FOLDER / filename

    plt.tight_layout()
    plt.savefig(
        chart_path,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    logger.info("Chart saved: %s", chart_path)

    return chart_path


def create_monthly_revenue_chart(sales):
    data = prepare_sales_data(sales)

    if data.empty:
        logger.warning("No valid sales data for monthly revenue chart")
        return None

    monthly = (
        data.groupby(data["sale_date"].dt.to_period("M"))["revenue"]
        .sum()
    )

    plt.figure(figsize=(10, 5))
    monthly.index = monthly.index.astype(str)
    monthly.plot(kind="line", marker="o")
    plt.title("Monthly Sales Revenue")
    plt.xlabel("Month")
    plt.ylabel("Revenue")

    return save_chart("monthly_revenue.png")


def create_product_revenue_chart(sales):
    data = prepare_sales_data(sales)

    if data.empty:
        logger.warning("No valid sales data for product revenue chart")
        return None

    revenue = (
        data.groupby("product")["revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(10, 5))
    revenue.plot(kind="bar")
    plt.title("Revenue by Product")
    plt.xlabel("Product")
    plt.ylabel("Revenue")

    return save_chart("product_revenue.png")


def create_customer_age_chart(customers):
    data = prepare_customer_data(customers)
    ages = data["age"].dropna()

    if ages.empty:
        logger.warning("No valid customer ages for age chart")
        return None

    plt.figure(figsize=(10, 5))
    plt.hist(ages, bins=8, edgecolor="black")
    plt.title("Customer Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of Customers")

    return save_chart("customer_age.png")


def create_tenure_charges_chart(customers):
    data = prepare_customer_data(customers)

    data = data.dropna(
        subset=["tenure_months", "monthly_charges"]
    )

    if data.empty:
        logger.warning("No valid data for tenure and charges chart")
        return None

    plt.figure(figsize=(10, 5))
    plt.scatter(
        data["tenure_months"],
        data["monthly_charges"]
    )
    plt.title("Customer Tenure vs Monthly Charges")
    plt.xlabel("Tenure in Months")
    plt.ylabel("Monthly Charges")

    return save_chart("tenure_charges.png")


def create_ticket_category_chart(tickets):
    if "category" not in tickets.columns:
        raise ValueError("Tickets data is missing category column")

    categories = tickets["category"].dropna()

    if categories.empty:
        logger.warning("No valid ticket categories for category chart")
        return None

    category_counts = categories.value_counts()

    plt.figure(figsize=(10, 5))
    category_counts.plot(kind="bar")
    plt.title("Tickets by Category")
    plt.xlabel("Category")
    plt.ylabel("Number of Tickets")

    return save_chart("ticket_categories.png")


def create_all_charts(customers, sales, tickets):
    CHART_FOLDER.mkdir(parents=True, exist_ok=True)

    chart_functions = [
        lambda: create_monthly_revenue_chart(sales),
        lambda: create_product_revenue_chart(sales),
        lambda: create_customer_age_chart(customers),
        lambda: create_tenure_charges_chart(customers),
        lambda: create_ticket_category_chart(tickets)
    ]

    generated_charts = []

    for create_chart in chart_functions:
        try:
            chart_path = create_chart()

            if chart_path is not None:
                generated_charts.append(chart_path)

        except Exception:
            logger.exception("Chart generation failed")

    return generated_charts
