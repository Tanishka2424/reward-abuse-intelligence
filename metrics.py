import pandas as pd
from rai.pipeline import run, evaluate, analyze
from rai.live import inject, SCENARIOS

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)

for seed in (7, 11, 42):  # a few seeds to show results are stable
    print(f"\n===== SEED {seed} =====")
    res = run(seed=seed)
    summary, by_scn = evaluate(res["scored"])
    print(summary); print(by_scn)

seed = 7
base = run(seed=seed, include_abuse=False)
acc = base["scored"][["scenario", "is_abusive"]].reset_index()
rows = []
for scn in SCENARIOS:
    for lvl in [0, 25, 50, 75, 100]:
        tx2, acc2, m2, bad, n_new, atk = inject(base["tx"], acc, base["merchants"], scn, seed=3, stealth=lvl / 100)
        S2 = analyze(tx2, acc2, m2, seed)["scored"]
        t = S2.loc[bad].tier
        rows.append({"attack": scn, "hiding_%": lvl, "attackers": len(bad),
                     "caught_Review": int((t == "Review").sum()),
                     "only_Monitor": int((t == "Monitor").sum()),
                     "missed": int((t == "Normal").sum()),
                     "innocent_in_Review": int(((S2.tier == "Review") & ~S2.index.isin(bad)).sum())})
print(pd.DataFrame(rows).to_string(index=False))