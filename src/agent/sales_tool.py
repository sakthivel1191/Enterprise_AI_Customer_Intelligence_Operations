
import math
import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CUSTOMERS_FILE = PROJECT_ROOT / "data" / "raw" / "customers.csv"
SALES_FILE = PROJECT_ROOT / "data" / "raw" / "sales.csv"

logger = logging.getLogger(__name__)


def load_sales_data():
    if not CUSTOMERS_FILE.is_file() or not SALES_FILE.is_file():
        raise FileNotFoundError("Customer or sales data file is missing.")

    customers = pd.read_csv(CUSTOMERS_FILE)
    sales = pd.read_csv(SALES_FILE)

    required_customer_columns = {
        "customer_id", "name", "churn"
    }

    required_sales_columns = {
        "sale_id", "customer_id", "product",
        "quantity", "unit_price"
    }

    if not required_customer_columns.issubset(customers.columns):
        raise ValueError("Customer dataset is missing required columns.")

    if not required_sales_columns.issubset(sales.columns):
        raise ValueError("Sales dataset is missing required columns.")

    customers["customer_id"] = customers["customer_id"].astype("string").str.strip()
    sales["customer_id"] = sales["customer_id"].astype("string").str.strip()

    if customers["customer_id"].isna().any() or customers["customer_id"].eq("").any():
        raise ValueError("Customer dataset contains missing customer IDs.")

    if customers["customer_id"].duplicated().any():
        raise ValueError("Customer dataset contains duplicate customer IDs.")

    if sales["customer_id"].isna().any() or sales["customer_id"].eq("").any():
        raise ValueError("Sales dataset contains missing customer IDs.")

    return customers, sales


def prepare_sales(sales):
    sales = sales.copy()

    sales["quantity"] = pd.to_numeric(
        sales["quantity"],
        errors="coerce"
    )

    sales["unit_price"] = pd.to_numeric(
        sales["unit_price"],
        errors="coerce"
    )

    if sales[["quantity", "unit_price"]].isna().any().any():
        raise ValueError("Sales dataset contains invalid numeric values.")

    if not sales["quantity"].map(math.isfinite).all():
        raise ValueError("Sales quantity contains invalid values.")

    if not sales["unit_price"].map(math.isfinite).all():
        raise ValueError("Sales price contains invalid values.")

    if (sales["quantity"] < 0).any() or (sales["unit_price"] < 0).any():
        raise ValueError("Sales quantity and price cannot be negative.")

    if sales["product"].isna().any():
        raise ValueError("Sales dataset contains missing product names.")

    sales["product"] = sales["product"].astype(str).str.strip()

    if sales["product"].eq("").any():
        raise ValueError("Sales dataset contains empty product names.")

    sales["revenue"] = sales["quantity"] * sales["unit_price"]

    if not sales["revenue"].map(math.isfinite).all():
        raise ValueError("Calculated revenue contains invalid values.")

    return sales


def get_sales_summary():
    try:
        customers, sales = load_sales_data()
        sales = prepare_sales(sales)

        product_revenue = {
            str(key): float(value)
            for key, value in sales.groupby("product")["revenue"].sum().items()
        }

        total_revenue = float(sales["revenue"].sum())

        if not math.isfinite(total_revenue):
            return {"error": "Calculated total revenue is invalid."}

        return {
            "total_customers": int(len(customers)),
            "total_sales": int(len(sales)),
            "total_revenue": total_revenue,
            "product_revenue": product_revenue
        }

    except Exception as error:
        logger.exception("Unable to retrieve sales summary: %s", type(error).__name__)
        return {
            "error": "Unable to retrieve the sales summary."
        }


def get_customer_details(customer_id):
    try:
        if customer_id is None or isinstance(customer_id, bool):
            return {"error": "Invalid customer ID."}

        customer_id = str(customer_id).strip()

        if not customer_id:
            return {"error": "Invalid customer ID."}

        customers, _ = load_sales_data()

        customer = customers[
            customers["customer_id"] == customer_id
        ]

        if customer.empty:
            return {"error": "Customer not found."}

        return customer.iloc[0].where(
            pd.notna(customer.iloc[0]), None
        ).to_dict()

    except Exception as error:
        logger.exception("Unable to retrieve customer details: %s", type(error).__name__)
        return {
            "error": "Unable to retrieve customer details."
        }


if __name__ == "__main__":
    print("SALES SUMMARY")
    print(get_sales_summary())

    print("\nCUSTOMER DETAILS")
    print(get_customer_details(1))
