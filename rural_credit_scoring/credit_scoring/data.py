"""Reproducible synthetic data for the rural credit-scoring prototype."""

import numpy as np
import pandas as pd

_DEMO_FIRST_NAMES = (
    "Asha",
    "Ravi",
    "Meera",
    "Arjun",
    "Kavita",
    "Nikhil",
    "Pooja",
    "Sanjay",
    "Leela",
    "Vijay",
    "Anita",
    "Kiran",
)


def demo_name_for_borrower(borrower_id: str) -> str:
    """Return a visibly fictional display label; it is not a model feature."""
    if not borrower_id.startswith("RB") or not borrower_id[2:].isdigit():
        raise ValueError("Borrower ID must use the generated RB<number> format.")
    number = int(borrower_id[2:])
    if number < 1:
        raise ValueError("Borrower ID number must be positive.")
    first_name = _DEMO_FIRST_NAMES[(number - 1) % len(_DEMO_FIRST_NAMES)]
    return f"{first_name} Demo {number:03d}"


def generate_synthetic_data(
    n_borrowers: int = 800, months: int = 6, seed: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return transactions, repayment history, and simulated future outcomes."""
    if n_borrowers < 50:
        raise ValueError("Generate at least 50 borrowers for a useful prototype dataset.")
    if months < 3:
        raise ValueError("Generate at least 3 months of activity.")

    rng = np.random.default_rng(seed)
    transaction_rows = []
    repayment_rows = []
    borrower_ids = [f"RB{index:05d}" for index in range(1, n_borrowers + 1)]
    start = pd.Timestamp("2026-01-01")

    for borrower_id in borrower_ids:
        monthly_income = float(rng.lognormal(mean=10.0, sigma=0.48))
        consistency = float(rng.beta(5, 2))
        repayment_reliability = float(rng.beta(7, 2))
        installment = max(500.0, monthly_income * rng.uniform(0.08, 0.18))

        for month in range(months):
            month_start = start + pd.DateOffset(months=month)
            income = monthly_income * rng.lognormal(
                mean=0, sigma=0.05 + (1 - consistency) * 0.55
            )
            transaction_rows.append(
                {
                    "borrower_id": borrower_id,
                    "date": month_start + pd.Timedelta(days=int(rng.integers(0, 5))),
                    "transaction_type": "income",
                    "amount": round(float(income), 2),
                }
            )

            for _ in range(int(rng.integers(1, 3))):
                transaction_rows.append(
                    {
                        "borrower_id": borrower_id,
                        "date": month_start + pd.Timedelta(days=int(rng.integers(5, 24))),
                        "transaction_type": "deposit",
                        "amount": round(float(income * rng.uniform(0.02, 0.16)), 2),
                    }
                )

            withdrawal_total = income * rng.uniform(0.30, 0.92)
            withdrawal_count = int(rng.integers(2, 6))
            for _ in range(withdrawal_count):
                transaction_rows.append(
                    {
                        "borrower_id": borrower_id,
                        "date": month_start + pd.Timedelta(days=int(rng.integers(4, 28))),
                        "transaction_type": "withdrawal",
                        "amount": round(float(withdrawal_total / withdrawal_count), 2),
                    }
                )

            payment_draw = rng.random()
            if payment_draw < repayment_reliability:
                status = "on_time"
                days_late = 0
                paid_amount = installment
                payment_day = int(rng.integers(5, 15))
            elif payment_draw < repayment_reliability + 0.18:
                status = "late"
                days_late = int(rng.integers(1, 25))
                paid_amount = installment * float(rng.uniform(0.7, 1.0))
                payment_day = min(27, 15 + days_late)
            else:
                status = "missed"
                days_late = 30
                paid_amount = 0.0
                payment_day = None

            repayment_rows.append(
                {
                    "borrower_id": borrower_id,
                    "month": month_start,
                    "scheduled_amount": round(float(installment), 2),
                    "paid_amount": round(float(paid_amount), 2),
                    "status": status,
                    "days_late": days_late,
                }
            )
            if paid_amount > 0 and payment_day is not None:
                transaction_rows.append(
                    {
                        "borrower_id": borrower_id,
                        "date": month_start + pd.Timedelta(days=payment_day),
                        "transaction_type": "repayment",
                        "amount": round(float(paid_amount), 2),
                    }
                )

    transactions = pd.DataFrame(transaction_rows)
    repayment_history = pd.DataFrame(repayment_rows)
    transactions["date"] = pd.to_datetime(transactions["date"])
    repayment_history["month"] = pd.to_datetime(repayment_history["month"])

    from .features import build_borrower_features

    features = build_borrower_features(transactions, repayment_history)
    logit = (
        -0.8
        + 2.5 * (features["on_time_repayment_rate"] - 0.65)
        + 1.1 * (features["income_consistency"] - 0.55)
        + 1.7 * (features["payment_coverage"] - 0.75)
        - 0.8 * (features["withdrawal_to_inflow_ratio"] - 0.70)
        - 0.025 * features["average_days_late"]
    )
    probabilities = 1 / (1 + np.exp(-logit.clip(-8, 8)))
    outcomes = pd.DataFrame(
        {
            "borrower_id": features["borrower_id"],
            "repaid": rng.binomial(1, probabilities.to_numpy()).astype(int),
        }
    )
    return transactions, repayment_history, outcomes
