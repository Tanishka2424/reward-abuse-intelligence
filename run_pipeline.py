import sys
from rai.pipeline import run, evaluate

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
res = run(seed=seed)
summary, by_scn = evaluate(res["scored"])
print(f"transactions: {len(res['tx']):,} | accounts: {len(res['scored']):,} | abusive (planted): {int(res['scored'].is_abusive.sum())}")
print("\n== Detection summary =="); print(summary.to_string())
print("\n== By scenario (accounts flagged by each layer / tier) =="); print(by_scn.to_string())
print("\n== Cycles found =="); print(res["cycles"].head(10).to_string() if len(res["cycles"]) else "none")
print("\n== Sweep clusters =="); print(res["clusters"][["hub", "shared_merchant", "n_accounts"]].to_string() if len(res["clusters"]) else "none")
print("\n== Merchants under watch =="); print(res["merchant_watch"].head(8)[["merchant", "reward_rate", "colluding", "received", "return_ratio", "customers_refunded_heavily"]].to_string())
