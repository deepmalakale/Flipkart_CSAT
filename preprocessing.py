import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/Customer_support_data.csv"
TARGET = "CSAT Score"
RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_COLUMNS = [
    "channel_name", "category", "Sub-category", "Customer_City",
    "Product_category", "Item_price", "connected_handling_time",
    "Agent_name", "Tenure Bucket", "Agent Shift",
    "response_time_minutes", "reported_hour", "reported_day_of_week",
    "reported_month", "is_weekend", "order_to_issue_hours"
]

DROP_COLUMNS = [
    "Unique id", "Order_id", "Customer Remarks", "Survey_response_Date",
    "issue_responded", "Supervisor", "Manager",
    "order_date_time", "Issue_reported at"
]

def find_column(df, name):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    return lookup.get(name.strip().lower())

def parse_dates(df):
    for name in ["order_date_time", "Issue_reported at", "issue_responded"]:
        col = find_column(df, name)
        if col:
            # Dataset dates are day-first in the supplied data.
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
    return df

def preprocess_and_split():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Put Customer_support_data.csv in data/."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop_duplicates().copy()

    target_col = find_column(df, TARGET)
    if target_col is None:
        raise ValueError("Target column 'CSAT Score' was not found.")

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).copy()
    df = df[df[target_col].isin([1, 2, 3, 4, 5])].copy()
    df[target_col] = df[target_col].astype(int)

    df = parse_dates(df)
    order_col = find_column(df, "order_date_time")
    issue_col = find_column(df, "Issue_reported at")
    response_col = find_column(df, "issue_responded")

    if issue_col and response_col:
        df["response_time_minutes"] = (
            df[response_col] - df[issue_col]
        ).dt.total_seconds() / 60
        df.loc[df["response_time_minutes"] < 0, "response_time_minutes"] = np.nan
    else:
        df["response_time_minutes"] = np.nan

    if issue_col:
        df["reported_hour"] = df[issue_col].dt.hour
        df["reported_day_of_week"] = df[issue_col].dt.dayofweek
        df["reported_month"] = df[issue_col].dt.month
        df["is_weekend"] = (df["reported_day_of_week"] >= 5).astype(float)
    else:
        for col in ["reported_hour", "reported_day_of_week", "reported_month", "is_weekend"]:
            df[col] = np.nan

    if order_col and issue_col:
        df["order_to_issue_hours"] = (
            df[issue_col] - df[order_col]
        ).dt.total_seconds() / 3600
        df.loc[df["order_to_issue_hours"] < 0, "order_to_issue_hours"] = np.nan
    else:
        df["order_to_issue_hours"] = np.nan

    # Use only features that exist in the supplied dataset or are engineered.
    X = pd.DataFrame(index=df.index)
    for col in FEATURE_COLUMNS:
        X[col] = df[col] if col in df.columns else np.nan

    for col in ["Item_price", "connected_handling_time", "response_time_minutes",
                "reported_hour", "reported_day_of_week", "reported_month",
                "is_weekend", "order_to_issue_hours"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X.loc[X[col] < 0, col] = np.nan

    # Remove columns with no usable values and constant columns.
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]

    if X.empty:
        raise ValueError("No usable feature columns remain after preprocessing.")

    y = df.loc[X.index, target_col].astype(int)
    feature_columns = X.columns.tolist()

    os.makedirs("results", exist_ok=True)
    with open("feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=4)
    with open("feature_selected.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(feature_columns))

    y.value_counts().sort_index().rename_axis("CSAT Score").to_csv(
        "results/csat_class_distribution.csv"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test, feature_columns

if __name__ == "__main__":
    result = preprocess_and_split()
    print("Training shape:", result[0].shape)
    print("Testing shape:", result[1].shape)
    print("Features:", result[4])
