
import pandas as pd


def validate_dataframe(data, name, required_columns):
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing_columns)}"
        )


def generate_summary(customers, sales, tickets):
    validate_dataframe(
        customers,
        "customers",
        ["churn", "age"]
    )

    validate_dataframe(
        sales,
        "sales",
        ["quantity", "unit_price", "product"]
    )

    validate_dataframe(
        tickets,
        "tickets",
        ["category", "priority"]
    )

    sales = sales.copy()
    customers = customers.copy()
    tickets = tickets.copy()

    sales["quantity"] = pd.to_numeric(
        sales["quantity"],
        errors="coerce"
    )

    sales["unit_price"] = pd.to_numeric(
        sales["unit_price"],
        errors="coerce"
    )

    if sales[["quantity", "unit_price"]].isna().any().any():
        raise ValueError(
            "Sales quantity and unit price contain invalid numeric values"
        )

    if (sales["quantity"] < 0).any() or (sales["unit_price"] < 0).any():
        raise ValueError(
            "Sales quantity and unit price cannot be negative"
        )

    sales["revenue"] = sales["quantity"] * sales["unit_price"]

    customers["age"] = pd.to_numeric(
        customers["age"],
        errors="coerce"
    )

    churn_values = customers["churn"].astype("string").str.strip()

    summary = {
        "total_customers": len(customers),
        "total_sales": len(sales),
        "total_tickets": len(tickets),
        "churned_customers": int(
            (churn_values == "Yes").sum()
        ),
        "average_customer_age": (
            round(customers["age"].mean(), 2)
            if customers["age"].notna().any()
            else None
        ),
        "total_revenue": float(sales["revenue"].sum())
    }

    revenue_by_product = (
        sales.groupby("product", dropna=False)["revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    quantity_by_product = (
        sales.groupby("product", dropna=False)["quantity"]
        .sum()
        .sort_values(ascending=False)
    )

    tickets_by_category = tickets["category"].value_counts(
        dropna=False
    )

    tickets_by_priority = tickets["priority"].value_counts(
        dropna=False
    )

    return {
        "summary": summary,
        "revenue_by_product": revenue_by_product,
        "quantity_by_product": quantity_by_product,
        "tickets_by_category": tickets_by_category,
        "tickets_by_priority": tickets_by_priority
    }
