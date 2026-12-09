"""Train, evaluate, and explain an illustrative repayment-likelihood model."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .features import FEATURE_COLUMNS


def train_and_score(
    features: pd.DataFrame, outcomes: pd.DataFrame, seed: int = 7
) -> tuple[RandomForestClassifier, pd.DataFrame, dict[str, float], pd.Series]:
    """Fit on synthetic outcomes, evaluate a holdout, and score all borrowers."""
    data = features.merge(outcomes, on="borrower_id", how="inner", validate="one_to_one")
    if len(data) < 50:
        raise ValueError("At least 50 labeled borrowers are required to train the model.")
    if data["repaid"].nunique() != 2:
        raise ValueError("Synthetic outcomes must include both repayment classes.")

    train_x, test_x, train_y, test_y = train_test_split(
        data[FEATURE_COLUMNS],
        data["repaid"],
        test_size=0.25,
        random_state=seed,
        stratify=data["repaid"],
    )
    model = RandomForestClassifier(
        n_estimators=160,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(train_x, train_y)

    test_probability = model.predict_proba(test_x)[:, 1]
    test_prediction = (test_probability >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(test_y, test_prediction)),
        "precision": float(precision_score(test_y, test_prediction, zero_division=0)),
        "recall": float(recall_score(test_y, test_prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_y, test_probability)),
    }
    probability = model.predict_proba(features[FEATURE_COLUMNS])[:, 1]
    scores = pd.DataFrame(
        {
            "borrower_id": features["borrower_id"].to_numpy(),
            "repayment_likelihood": probability,
            "credit_score": np.rint(300 + 550 * probability).astype(int),
        }
    )
    scores["assessment"] = pd.cut(
        scores["repayment_likelihood"],
        bins=[-np.inf, 0.55, 0.75, np.inf],
        labels=["Needs review", "Moderate", "Stronger profile"],
    ).astype(str)
    return model, scores, metrics, train_x.median()


def feature_sensitivity(
    model: RandomForestClassifier,
    borrower_features: pd.Series,
    portfolio_medians: pd.Series,
) -> pd.DataFrame:
    """Compare a score with one feature at a time set to the portfolio median."""
    baseline = pd.DataFrame([borrower_features[FEATURE_COLUMNS].to_dict()])
    base_probability = float(model.predict_proba(baseline)[0, 1])
    rows = []
    for feature in FEATURE_COLUMNS:
        changed = baseline.copy()
        changed.loc[0, feature] = portfolio_medians[feature]
        changed_probability = float(model.predict_proba(changed)[0, 1])
        rows.append(
            {
                "feature": feature,
                "impact": base_probability - changed_probability,
                "borrower_value": float(baseline.loc[0, feature]),
                "portfolio_median": float(portfolio_medians[feature]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "impact", key=lambda values: values.abs(), ascending=False
    ).reset_index(drop=True)
