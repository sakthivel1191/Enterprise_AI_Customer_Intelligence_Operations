
import logging
from pathlib import Path

from src.ingestion.loaders import load_all_datasets
from src.ingestion.cleaning import (
    clean_customers,
    clean_sales,
    clean_tickets
)
from src.analytics.summary import generate_summary
from src.analytics.visualizations import create_all_charts


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_FOLDER = PROJECT_ROOT / "reports" / "eda"

logger = logging.getLogger(__name__)


def generate_eda_report():
    REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

    customers, sales, tickets = load_all_datasets()

    customers = clean_customers(customers)
    sales = clean_sales(sales)
    tickets = clean_tickets(tickets)

    if customers.empty:
        raise ValueError("No valid customer records available for EDA")

    if sales.empty:
        raise ValueError("No valid sales records available for EDA")

    if tickets.empty:
        raise ValueError("No valid ticket records available for EDA")

    result = generate_summary(
        customers,
        sales,
        tickets
    )

    charts = create_all_charts(
        customers,
        sales,
        tickets
    )

    if not isinstance(result, dict):
        raise TypeError("generate_summary must return a dictionary")

    required_sections = {
        "summary",
        "revenue_by_product",
        "tickets_by_category",
        "tickets_by_priority"
    }

    missing_sections = required_sections - set(result)

    if missing_sections:
        raise ValueError(
            f"EDA summary is missing sections: {sorted(missing_sections)}"
        )

    report_path = REPORT_FOLDER / "eda_report.txt"
    temporary_path = REPORT_FOLDER / "eda_report.tmp"

    with open(temporary_path, "w", encoding="utf-8") as file:
        file.write("ENTERPRISE AI PLATFORM - EDA REPORT\n")
        file.write("=" * 45 + "\n\n")

        file.write("DATASET INFORMATION\n")
        file.write("-" * 25 + "\n")
        file.write(f"Customers: {customers.shape}\n")
        file.write(f"Sales: {sales.shape}\n")
        file.write(f"Tickets: {tickets.shape}\n\n")

        file.write("CUSTOMER AND SALES SUMMARY\n")
        file.write("-" * 30 + "\n")

        for key, value in result["summary"].items():
            file.write(f"{key}: {value}\n")

        file.write("\nREVENUE BY PRODUCT\n")
        file.write("-" * 25 + "\n")
        file.write(result["revenue_by_product"].to_string())

        file.write("\n\nTICKET CATEGORY DISTRIBUTION\n")
        file.write("-" * 30 + "\n")
        file.write(result["tickets_by_category"].to_string())

        file.write("\n\nTICKET PRIORITY DISTRIBUTION\n")
        file.write("-" * 30 + "\n")
        file.write(result["tickets_by_priority"].to_string())

        file.write("\n\nGENERATED CHARTS\n")
        file.write("-" * 20 + "\n")

        valid_charts = []

        for chart in charts:
            chart_path = Path(chart)

            if chart_path.is_file():
                valid_charts.append(chart_path)
                file.write(f"{chart_path.name}\n")
            else:
                logger.warning("Chart file not found: %s", chart_path)

        if not valid_charts:
            file.write("No chart files were generated.\n")

    temporary_path.replace(report_path)

    logger.info("EDA report created: %s", report_path)

    return report_path


if __name__ == "__main__":
    report = generate_eda_report()
    print("EDA report created:", report)
