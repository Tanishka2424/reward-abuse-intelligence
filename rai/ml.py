"""Layer 3: unsupervised anomaly detection (Isolation Forest). No labels are used for training.
(XGBoost from the synopsis is NOT built: it needs trustworthy labels, and ours are self-generated.)"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

LOG_COLS = ["n_p2m", "spend", "reward", "top_merchant_count", "max_per_hour",
            "p2p_out_n", "p2p_in_n", "p2p_in_senders", "payout_in"]
RATIO_COLS = ["reward_per_spend", "top_merchant_share", "small_share", "payout_ratio",
              "roundtrip_ratio", "reciprocity"]


def anomaly_scores(f, seed=7):
    X = pd.concat([np.log1p(f[LOG_COLS]), f[RATIO_COLS]], axis=1)
    Z = StandardScaler().fit_transform(X)
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(Z)
    raw = -iso.score_samples(Z)
    rank = pd.Series(raw, index=f.index).rank(pct=True)
    ml_norm = ((rank - .90) / .10).clip(0, 1)       # only the top 10% most unusual contribute
    med = X.median()
    scale = np.maximum(1.4826 * (X - med).abs().median(), X.std()).replace(0, 1.0)  # never divide by ~0
    rz = ((X - med) / scale).clip(upper=99)
    top = []
    for acc in f.index:
        zs = rz.loc[acc].sort_values(ascending=False).head(3)
        top.append([f"ML: {c} is far above what most accounts do (about {v:.0f}x the normal spread)" for c, v in zs.items() if v > 3])
    return pd.DataFrame({"ml_rank": rank, "ml_score": ml_norm, "ml_reasons": top}, index=f.index)
