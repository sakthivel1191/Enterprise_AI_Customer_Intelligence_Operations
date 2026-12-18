
import logging

import pandas as pd


logger = logging.getLogger(__name__)

VALID_MERGE_TYPES = {"inner", "left", "right", "outer"}


def validate_dataframe(data, name, required_columns):
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")

    if data.empty:
        raise ValueError(f"{name} cannot be empty")

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing_columns)}"
        )

    if data["customer_id"].isna().any():
        raise ValueError(f"{name} contains missing customer IDs")


def validate_merge_type(how):
    if how not in VALID_MERGE_TYPES:
        raise ValueError(
            f"Invalid merge type: {how}. "
            f"Choose from {sorted(VALID_MERGE_TYPES)}"
        )


def validate_customers(customers):
    validate_dataframe(
        customers,
        "customers",
        ["customer_id"]
    )

    if customers["customer_id"].duplicated().any():
        raise ValueError("Customers dataset contains duplicate customer IDs")


def merge_customers_sales(customers, sales, how="inner"):
    validate_merge_type(how)
    validate_customers(customers)

    validate_dataframe(
        sales,
        "sales",
        ["customer_id"]
    )

    return pd.merge(
        customers,
        sales,
        on="customer_id",
        how=how,
        validate="one_to_many",
        suffixes=("_customer", "_sale")
    )


def merge_customers_tickets(customers, tickets, how="left"):
    validate_merge_type(how)
    validate_customers(customers)

    validate_dataframe(
        tickets,
        "tickets",
        ["customer_id"]
    )

    return pd.merge(
        customers,
        tickets,
        on="customer_id",
        how=how,
        validate="one_to_many",
        suffixes=("_customer", "_ticket")
    )


def merge_all_datasets(customers, sales, tickets):
    validate_customers(customers)

    validate_dataframe(
        sales,
        "sales",
        ["customer_id"]
    )

    validate_dataframe(
        tickets,
        "tickets",
        ["customer_id"]
    )

    customer_sales = merge_customers_sales(
        customers,
        sales,
        how="left"
    )

    if sales["customer_id"].duplicated().any() and tickets["customer_id"].duplicated().any():
        logger.warning(
            "Both sales and tickets contain multiple records per customer. "
            "The final merge may multiply rows."
        )

    complete_data = pd.merge(
        customer_sales,
        tickets,
        on="customer_id",
        how="left",
        validate="many_to_many",
        suffixes=("_sale", "_ticket")
    )

    return complete_data


def calculate_sales_revenue(sales):
    validate_dataframe(
        sales,
        "sales",
        ["quantity", "unit_price"]
    )

    result = sales.copy()

    quantity = pd.to_numeric(
        result["quantity"],
        errors="coerce"
    )

    unit_price = pd.to_numeric(
        result["unit_price"],
        errors="coerce"
    )

    if quantity.isna().any() or unit_price.isna().any():
        raise ValueError(
            "Sales quantity and unit price must contain valid numeric values"
        )

    if (quantity < 0).any() or (unit_price < 0).any():
        raise ValueError(
            "Sales quantity and unit price cannot be negative"
        )

    result["revenue"] = quantity * unit_price

    return result
