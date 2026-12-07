"""Layer 1: transparent rules. Each fired rule adds weight and a human-readable reason."""
import pandas as pd

# (code, description, weight, predicate on one feature row)
RULES = [
    ("R1_VELOCITY", "Burst of merchant payments within one hour", .30, lambda r, c: r.max_per_hour >= 6),
    ("R2_REPEAT_PAIR", "Very many payments to the same merchant", .25, lambda r, c: r.top_merchant_count >= 45),
    ("R3_SMALL_LOOP", "Mostly low-value payments at high volume", .20, lambda r, c: r.small_share >= .7 and r.n_p2m >= 40),
    ("R4_REWARD_RATIO", "Reward-per-rupee in top 3% of population", .15, lambda r, c: r.reward_per_spend >= c["rps_p97"] and r.n_p2m >= 8),
    ("R5_ROUND_TRIP", "Merchant returned >=50% of what the user paid", .50, lambda r, c: r.roundtrip_ratio >= .5 and r.spend >= 3000),
]


def apply_rules(f):
    ctx = {"rps_p97": f.reward_per_spend.quantile(.97)}
    scores, reasons, codes = [], [], []
    for r in f.itertuples():
        s, rs, cs = 0.0, [], []
        for code, desc, w, fn in RULES:
            if fn(r, ctx):
                s += w
                cs.append(code)
                rs.append(f"{code}: {desc}")
        scores.append(min(1.0, s))
        reasons.append(rs)
        codes.append(cs)
    return pd.DataFrame({"rule_score": scores, "rule_reasons": reasons, "rule_codes": codes}, index=f.index)
