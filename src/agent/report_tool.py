
import json
import logging
import math
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CUSTOMERS_FILE = PROJECT_ROOT / "data" / "raw" / "customers.csv"
SALES_FILE = PROJECT_ROOT / "data" / "raw" / "sales.csv"
TICKETS_FILE = PROJECT_ROOT / "data" / "raw" / "tickets.csv"

OUTPUT_FILE = PROJECT_ROOT / "reports" / "agent" / "business_report.json"

logger = logging.getLogger(__name__)


def load_csv(file_path, required_columns):
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required data file not found: {file_path.name}"
        )

    try:
        dataframe = pd.read_csv(file_path)
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as error:
        raise ValueError(
            f"Unable to read {file_path.name}."
        ) from error

    missing_columns = set(required_columns) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    return dataframe


def prepare_sales_data(sales):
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
        raise ValueError(
            "Sales data contains invalid quantity or unit price values."
        )

    for column in ["quantity", "unit_price"]:
        if not sales[column].map(math.isfinite).all():
            raise ValueError(
                f"Sales data contains invalid {column} values."
            )

    if (sales["quantity"] < 0).any() or (sales["unit_price"] < 0).any():
        raise ValueError(
            "Sales quantity and unit price cannot be negative."
        )

    if sales["product"].isna().any():
        raise ValueError("Sales data contains missing product names.")

    sales["product"] = sales["product"].astype(str).str.strip()

    if sales["product"].eq("").any():
        raise ValueError("Sales data contains empty product names.")

    sales["revenue"] = sales["quantity"] * sales["unit_price"]

    if not sales["revenue"].map(math.isfinite).all():
        raise ValueError("Sales data contains invalid calculated revenue.")

    return sales


def prepare_customer_data(customers):
    customers = customers.copy()

    if customers["churn"].isna().any():
        raise ValueError("Customer data contains missing churn values.")

    customers["churn"] = (
        customers["churn"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not customers["churn"].isin({"yes", "no"}).all():
        raise ValueError("Customer data contains invalid churn labels.")

    return customers


def prepare_ticket_data(tickets):
    tickets = tickets.copy()

    for column in ["category", "priority"]:
        if tickets[column].isna().any():
            raise ValueError(
                f"Ticket data contains missing {column} values."
            )

        tickets[column] = tickets[column].astype(str).str.strip()

        if tickets[column].eq("").any():
            raise ValueError(
                f"Ticket data contains empty {column} values."
            )

    return tickets


def save_report(report):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=OUTPUT_FILE.parent,
            suffix=".tmp",
            delete=False
        ) as file:
            temporary_file = Path(file.name)

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_file, OUTPUT_FILE)

    except (OSError, TypeError, ValueError):
        if temporary_file and temporary_file.exists():
            temporary_file.unlink(missing_ok=True)
        raise


def generate_business_report():
    customers = load_csv(
        CUSTOMERS_FILE,
        ["customer_id", "churn"]
    )

    sales = load_csv(
        SALES_FILE,
        ["sale_id", "quantity", "unit_price", "product"]
    )

    tickets = load_csv(
        TICKETS_FILE,
        ["ticket_id", "category", "priority"]
    )

    customers = prepare_customer_data(customers)
    sales = prepare_sales_data(sales)
    tickets = prepare_ticket_data(tickets)

    churn_count = int(
        customers["churn"].eq("yes").sum()
    )

    total_customers = int(len(customers))
    total_revenue = float(sales["revenue"].sum())

    average_sale_value = (
        float(sales["revenue"].mean())
        if not sales.empty else 0.0
    )

    if not math.isfinite(total_revenue):
        raise ValueError("Total revenue calculation is invalid.")

    if not math.isfinite(average_sale_value):
        raise ValueError("Average sale value calculation is invalid.")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "customer_summary": {
            "total_customers": total_customers,
            "churned_customers": churn_count,
            "churn_rate": round(
                churn_count / total_customers * 100,
                2
            ) if total_customers else 0.0
        },
        "sales_summary": {
            "total_sales": int(len(sales)),
            "total_revenue": total_revenue,
            "average_sale_value": average_sale_value
        },
        "ticket_summary": {
            "total_tickets": int(len(tickets)),
            "category_distribution": {
                str(key): int(value)
                for key, value in tickets["category"].value_counts().items()
            },
            "priority_distribution": {
                str(key): int(value)
                for key, value in tickets["priority"].value_counts().items()
            }
        }
    }

    save_report(report)

    return report


if __name__ == "__main__":
    try:
        result = generate_business_report()

        print("BUSINESS REPORT")
        print(json.dumps(result, indent=4))

        print("\nReport saved:", OUTPUT_FILE)

    except Exception as error:
        logger.exception(
            "Business report generation failed: %s",
            type(error).__name__
        )
        print("Unable to generate the business report.")
