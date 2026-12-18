
import pandas as pd


def validate_columns(df, required_columns, dataset_name):
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"{dataset_name} must be a pandas DataFrame."
        )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            f"{missing_columns}"
        )


def remove_duplicates(df):
    return df.drop_duplicates().copy()


def clean_missing_values(df):
    df = df.copy()

    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            continue

        elif pd.api.types.is_numeric_dtype(df[column]):
            median_value = df[column].median()

            if pd.notna(median_value):
                df[column] = df[column].fillna(median_value)

        else:
            mode_values = df[column].mode(dropna=True)

            if not mode_values.empty:
                df[column] = df[column].fillna(
                    mode_values.iloc[0]
                )

    return df


def clean_identifier(df, column, dataset_name):
    df = df.copy()

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    df = df.dropna(subset=[column]).copy()

    if df.empty:
        raise ValueError(
            f"{dataset_name} contains no valid records. "
            f"All values in {column} are missing or invalid."
        )

    if (df[column] % 1 != 0).any():
        raise ValueError(
            f"{dataset_name} contains non-integer values "
            f"in identifier column {column}."
        )

    df[column] = df[column].astype("int64")

    return df


def clean_customers(df):
    required_columns = [
        "customer_id",
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "churn"
    ]

    validate_columns(
        df,
        required_columns,
        "Customers dataset"
    )

    df = remove_duplicates(df)

    df = clean_identifier(
        df,
        "customer_id",
        "Customers dataset"
    )

    numeric_columns = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = clean_missing_values(df)

    df = df.dropna(
        subset=["churn"]
    ).copy()

    if df.empty:
        raise ValueError(
            "Customers dataset contains no valid churn labels."
        )

    df["churn"] = (
        df["churn"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    valid_churn_values = {"Yes", "No"}

    invalid_values = set(df["churn"].unique()) - valid_churn_values

    if invalid_values:
        raise ValueError(
            f"Customers dataset contains invalid churn labels: "
            f"{sorted(invalid_values)}"
        )

    return df


def clean_sales(df):
    required_columns = [
        "sale_id",
        "customer_id",
        "quantity",
        "unit_price",
        "sale_date"
    ]

    validate_columns(
        df,
        required_columns,
        "Sales dataset"
    )

    df = remove_duplicates(df)

    df = clean_identifier(
        df,
        "sale_id",
        "Sales dataset"
    )

    df = clean_identifier(
        df,
        "customer_id",
        "Sales dataset"
    )

    df["quantity"] = pd.to_numeric(
        df["quantity"],
        errors="coerce"
    )

    df["unit_price"] = pd.to_numeric(
        df["unit_price"],
        errors="coerce"
    )

    df["sale_date"] = pd.to_datetime(
        df["sale_date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "quantity",
            "unit_price",
            "sale_date"
        ]
    ).copy()

    df = df[
        (df["quantity"] > 0)
        & (df["unit_price"] >= 0)
    ].copy()

    if df.empty:
        raise ValueError(
            "Sales dataset contains no valid sales records."
        )

    df["sale_id"] = df["sale_id"].astype("int64")
    df["customer_id"] = df["customer_id"].astype("int64")

    return df


def clean_tickets(df):
    required_columns = [
        "ticket_id",
        "customer_id",
        "ticket_text",
        "category",
        "priority"
    ]

    validate_columns(
        df,
        required_columns,
        "Tickets dataset"
    )

    df = remove_duplicates(df)

    df = clean_identifier(
        df,
        "ticket_id",
        "Tickets dataset"
    )

    df = clean_identifier(
        df,
        "customer_id",
        "Tickets dataset"
    )

    for column in ["ticket_text", "category", "priority"]:
        df[column] = df[column].astype("string").str.strip()

    df = df.dropna(
        subset=[
            "ticket_text",
            "category",
            "priority"
        ]
    ).copy()

    df = df[
        (df["ticket_text"] != "")
        & (df["category"] != "")
        & (df["priority"] != "")
    ].copy()

    if df.empty:
        raise ValueError(
            "Tickets dataset contains no valid ticket records."
        )

    df["ticket_id"] = df["ticket_id"].astype("int64")
    df["customer_id"] = df["customer_id"].astype("int64")

    return df
