"""Combine the three layers into a 0-100 risk score + tier + reasons.

risk = 100 * (1 - (1 - .70*rules) * (1 - .80*graph) * (1 - .50*ml))   # noisy-OR
Weights are HAND-SET (not learned). Each layer is capped so no layer alone can be certain,
and independent layers agreeing push the score up. Thresholds: Monitor >= 30, Review >= 60.
"""
import pandas as pd

W_RULES, W_GRAPH, W_ML = .70, .80, .50
MONITOR, REVIEW = 30, 60


def combine(f, rules, graph, ml):
    d = f.join(rules).join(graph).join(ml)
    d["risk"] = 100 * (1 - (1 - W_RULES * d.rule_score) * (1 - W_GRAPH * d.graph_score) * (1 - W_ML * d.ml_score))
    d["tier"] = pd.cut(d.risk, [-1, MONITOR, REVIEW, 101], labels=["Normal", "Monitor", "Review"], right=False)
    d["reasons"] = [g + r + m for r, g, m in zip(d.rule_reasons, d.graph_evidence, d.ml_reasons)]
    return d
