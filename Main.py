import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)


def load_data(filepath: str = "sample_data.csv") -> pd.DataFrame:
    """Load and clean retail transaction data."""
    df = pd.read_csv(filepath)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df = df.dropna(subset=["CustomerID", "Description"])
    df = df[df["Quantity"] > 0]
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    return df


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency, Frequency, and Monetary metrics and segment customers."""
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    ).reset_index()

    # Assign 1-4 quartile scores (handles small sample sizes safely with rank)
    rfm["R_Score"] = pd.qcut(rfm["Recency"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)

    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

    def label_segment(score: int) -> str:
        if score >= 10:
            return "Champions"
        elif score >= 8:
            return "Loyal Customers"
        elif score >= 6:
            return "Potential Loyalists"
        else:
            return "At Risk"

    rfm["Segment"] = rfm["RFM_Score"].apply(label_segment)
    return rfm


def run_apriori(df: pd.DataFrame, min_support: float = 0.2, min_confidence: float = 0.5) -> pd.DataFrame:
    """Perform Market Basket Analysis using the Apriori algorithm."""
    basket = (
        df.groupby(["InvoiceNo", "Description"])["Quantity"]
        .sum()
        .unstack()
        .fillna(0)
    )
    # Convert quantities to binary (True/False) matrix
    basket_encoded = basket > 0

    frequent_itemsets = apriori(basket_encoded, min_support=min_support, use_colnames=True)
    if frequent_itemsets.empty:
        return pd.DataFrame()

    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules.sort_values(by=["lift", "confidence"], ascending=False)

    # Convert frozensets to readable strings for export/printing
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(list(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(list(s)))
    return rules[["antecedents", "consequents", "support", "confidence", "lift"]]


def save_plots(rfm: pd.DataFrame, rules: pd.DataFrame) -> None:
    """Generate and save summary charts to outputs/."""
    sns.set_theme(style="whitegrid")

    # 1. RFM Segment Distribution
    plt.figure(figsize=(8, 5))
    order = rfm["Segment"].value_counts().index
    sns.countplot(data=rfm, x="Segment", order=order, palette="viridis")
    plt.title("Customer Distribution by RFM Segment")
    plt.xlabel("Segment")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig("outputs/rfm_segments.png", dpi=150)
    plt.close()

    # 2. Top Association Rules by Lift
    if not rules.empty:
        top_rules = rules.head(10).copy()
        top_rules["Rule"] = top_rules["antecedents"] + " -> " + top_rules["consequents"]
        plt.figure(figsize=(9, 5))
        sns.barplot(data=top_rules, x="lift", y="Rule", palette="magma")
        plt.title("Top Apriori Association Rules (by Lift)")
        plt.xlabel("Lift")
        plt.ylabel("Association Rule")
        plt.tight_layout()
        plt.savefig("outputs/top_apriori_rules.png", dpi=150)
        plt.show()
        plt.close()


def main() -> None:
    df = load_data("sample_data.csv")
    print(f"Loaded {len(df)} transactions across {df['CustomerID'].nunique()} customers.\n")

    rfm = compute_rfm(df)
    print("=== RFM Customer Segments ===")
    print(rfm[["CustomerID", "Recency", "Frequency", "Monetary", "RFM_Score", "Segment"]].head(10))
    rfm.to_csv("outputs/rfm_results.csv", index=False)

    rules = run_apriori(df, min_support=0.2, min_confidence=0.5)
    print("\n=== Top Apriori Association Rules ===")
    if not rules.empty:
        print(rules.head(10).to_string(index=False))
        rules.to_csv("outputs/apriori_rules.csv", index=False)
    else:
        print("No association rules met the support/confidence thresholds.")

    save_plots(rfm, rules)
    print("\nDone! Charts and CSV outputs saved to outputs/")


if __name__ == "__main__":
    main()