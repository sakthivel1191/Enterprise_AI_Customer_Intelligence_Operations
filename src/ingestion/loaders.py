
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_FOLDER = PROJECT_ROOT / "data" / "raw"


def load_csv(filename):
    file_path = RAW_DATA_FOLDER / filename
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(file_path)


def load_excel(filename):
    file_path = RAW_DATA_FOLDER / filename
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_excel(file_path)


def load_json(filename):
    file_path = RAW_DATA_FOLDER / filename
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_json(file_path)


def load_all_datasets():
    customers = load_csv("customers.csv")
    sales = load_csv("sales.csv")
    tickets = load_csv("tickets.csv")

    return customers, sales, tickets
