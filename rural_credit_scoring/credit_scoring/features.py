"""Convert transaction and repayment records into borrower-level features."""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "average_monthly_income",
    "income_consistency",
    "average_monthly_deposits",
    "average_monthly_withdrawals",
    "withdrawal_to_inflow_ratio",
    "monthly_transaction_count",
    "on_time_repayment_rate",
    "payment_coverage",
    "average_days_late",
]

FEATURE_LABELS = {
    "average_monthly_income": "Average monthly income",
    "income_consistency": "Income consistency",
    "average_monthly_deposits": "Average monthly deposits",
    "average_monthly_withdrawals": "Average monthly withdrawals",
    "withdrawal_to_inflow_ratio": "Withdrawals as share of inflows",
    "monthly_transaction_count": "Monthly transaction activity",
    "on_time_repayment_rate": "On-time repayment rate",
    "payment_coverage": "Historical payment coverage",
    "average_days_late": "Average days late",
}


def build_borrower_features(
    transactions: pd.DataFrame, repayment_history: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate transaction and repayment records without using future outcomes."""
    required_tx = {"borrower_id", "date", "transaction_type", "amount"}
    required_history = {
        "borrower_id",
        "scheduled_amount",
        "paid_amount",
        "status",
        "days_late",
    }
    if missing := required_tx.difference(transactions.columns):
        raise ValueError(f"Transactions missing columns: {', '.join(sorted(missing))}")
    if missing := required_history.difference(repayment_history.columns):
        raise ValueError(
            f"Repayment history missing columns: {', '.join(sorted(missing))}"
        )
    if transactions.empty or repayment_history.empty:
        raise ValueError("Transactions and repayment history must not be empty.")
    if (transactions["amount"] < 0).any():
        raise ValueError("Transaction amounts must be non-negative.")
    if (repayment_history["scheduled_amount"] <= 0).any():
        raise ValueError("Scheduled repayment amounts must be positive.")

    tx = transactions.copy()
    tx["date"] = pd.to_datetime(tx["date"], errors="raise")
    tx["month"] = tx["date"].dt.to_period("M")
    tx["inflow"] = tx["amount"].where(tx["transaction_type"].isin(["income", "deposit"]), 0)
    tx["withdrawal"] = tx["amount"].where(tx["transaction_type"] == "withdrawal", 0)

    monthly = (
        tx.groupby(["borrower_id", "month"], observed=True)
        .agg(
            income=("amount", lambda amounts: amounts[tx.loc[amounts.index, "transaction_type"].eq("income")].sum()),
            deposits=("amount", lambda amounts: amounts[tx.loc[amounts.index, "transaction_type"].eq("deposit")].sum()),
            withdrawals=("withdrawal", "sum"),
            transaction_count=("amount", "size"),
            inflows=("inflow", "sum"),
        )
        .reset_index()
    )
    cashflow = (
        monthly.groupby("borrower_id")
        .agg(
            average_monthly_income=("income", "mean"),
            income_std=("income", "std"),
            average_monthly_deposits=("deposits", "mean"),
            average_monthly_withdrawals=("withdrawals", "mean"),
            average_monthly_inflows=("inflows", "mean"),
            monthly_transaction_count=("transaction_count", "mean"),
        )
        .reset_index()
    )
    cashflow["income_consistency"] = (
        1 - cashflow["income_std"].fillna(0) / cashflow["average_monthly_income"].clip(lower=1)
    ).clip(0, 1)
    cashflow["withdrawal_to_inflow_ratio"] = (
        cashflow["average_monthly_withdrawals"]
        / cashflow["average_monthly_inflows"].clip(lower=1)
    ).clip(0, 2)

    history = repayment_history.copy()
    history["on_time"] = history["status"].eq("on_time").astype(float)
    history["days_late"] = pd.to_numeric(history["days_late"], errors="raise")
    history["scheduled_amount"] = pd.to_numeric(
        history["scheduled_amount"], errors="raise"
    )
    history["paid_amount"] = pd.to_numeric(history["paid_amount"], errors="raise")
    history["coverage"] = (
        history["paid_amount"] / history["scheduled_amount"]
    ).clip(0, 1)
    repayment = (
        history.groupby("borrower_id")
        .agg(
            on_time_repayment_rate=("on_time", "mean"),
            payment_coverage=("coverage", "mean"),
            average_days_late=("days_late", "mean"),
        )
        .reset_index()
    )

    features = cashflow.merge(repayment, on="borrower_id", how="outer")
    features[FEATURE_COLUMNS] = (
        features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    )
    return features[["borrower_id", *FEATURE_COLUMNS]].sort_values(
        "borrower_id"
    ).reset_index(drop=True)
