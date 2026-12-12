import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/Customer_support_data.csv"
RESULT_DIR = "results/eda"
sns.set_theme(style="whitegrid")

def find_column(df, name):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    return lookup.get(name.strip().lower())

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()

def run_eda():
    os.makedirs(RESULT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    target = find_column(df, "CSAT Score")
    if target is None:
        raise ValueError("CSAT Score column missing.")
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df[df[target].isin([1, 2, 3, 4, 5])].copy()

    df[target].value_counts().sort_index().plot(kind="bar")
    plt.title("CSAT Score Distribution")
    plt.xlabel("CSAT Score")
    plt.ylabel("Number of Records")
    save_plot("csat_distribution.png")

    missing = df.isna().sum().sort_values(ascending=False)
    missing.to_csv(os.path.join(RESULT_DIR, "missing_values.csv"), header=["Missing Count"])
    missing.head(20).sort_values().plot(kind="barh")
    plt.title("Missing Values by Column")
    plt.xlabel("Missing Count")
    save_plot("missing_values.png")

    for col, prefix in [("channel_name", "channel"), ("category", "category"),
                        ("Product_category", "product_category")]:
        actual = find_column(df, col)
        if actual:
            summary = df.groupby(actual)[target].agg(["count", "mean"]).sort_values("count", ascending=False)
            summary.to_csv(os.path.join(RESULT_DIR, f"{prefix}_csat_summary.csv"))
            summary["count"].head(20).sort_values().plot(kind="barh")
            plt.title(f"Records by {actual}")
            plt.xlabel("Count")
            save_plot(f"{prefix}_distribution.png")

    issue = find_column(df, "Issue_reported at")
    response = find_column(df, "issue_responded")
    if issue and response:
        issue_dt = pd.to_datetime(df[issue], errors="coerce", dayfirst=True)
        response_dt = pd.to_datetime(df[response], errors="coerce", dayfirst=True)
        df["response_time_minutes"] = (response_dt - issue_dt).dt.total_seconds() / 60
        df.loc[df["response_time_minutes"] < 0, "response_time_minutes"] = np.nan
        df.groupby(target)["response_time_minutes"].agg(["count", "mean", "median"]).to_csv(
            os.path.join(RESULT_DIR, "response_time_by_csat.csv")
        )
        df.boxplot(column="response_time_minutes", by=target)
        plt.title("Response Time by CSAT Score")
        plt.suptitle("")
        plt.xlabel("CSAT Score")
        plt.ylabel("Response Time (minutes)")
        save_plot("response_time_by_csat.png")

    handling = find_column(df, "connected_handling_time")
    if handling:
        df[handling] = pd.to_numeric(df[handling], errors="coerce")
        df.groupby(target)[handling].agg(["count", "mean", "median"]).to_csv(
            os.path.join(RESULT_DIR, "handling_time_by_csat.csv")
        )
        df.boxplot(column=handling, by=target)
        plt.title("Connected Handling Time by CSAT Score")
        plt.suptitle("")
        plt.xlabel("CSAT Score")
        plt.ylabel("Connected Handling Time")
        save_plot("handling_time_by_csat.png")

    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] > 1:
        numeric.corr().to_csv(os.path.join(RESULT_DIR, "numeric_correlation.csv"))
        plt.figure(figsize=(10, 7))
        sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
        plt.title("Numeric Feature Correlation")
        save_plot("numeric_correlation.png")

    with open(os.path.join(RESULT_DIR, "eda_insights.txt"), "w", encoding="utf-8") as f:
        f.write("EDA completed for valid CSAT scores 1-5.\n")
        f.write("Response time is calculated from issue_responded minus Issue_reported at.\n")
        f.write("Correlations and group summaries are descriptive, not causal.\n")
    print("EDA outputs saved in", RESULT_DIR)

if __name__ == "__main__":
    run_eda()
