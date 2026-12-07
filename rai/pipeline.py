import pandas as pd
from . import data_gen, features, rules, graph, ml, scoring


def run(seed=7, n_users=1500, include_abuse=True):
    tx, accounts, merchants = data_gen.generate(seed=seed, n_users=n_users, include_abuse=include_abuse)
    return analyze(tx, accounts, merchants, seed)


def analyze(tx, accounts, merchants, seed=7):
    users = accounts.account.tolist()
    f = features.build_features(tx, users)
    r = rules.apply_rules(f)
    G = graph.build_graph(tx)
    g, cycles, clusters = graph.detect(G, users)
    m = ml.anomaly_scores(f, seed=seed)
    scored = scoring.combine(f, r, g, m).join(accounts.set_index("account"))
    watch = graph.merchant_watch(tx, merchants)
    return {"tx": tx, "scored": scored, "cycles": cycles, "clusters": clusters,
            "merchant_watch": watch, "merchants": merchants, "G": G}


def evaluate(scored):
    s = scored
    abusive = s.is_abusive == 1
    out = {}
    for name, flag in [("Rules only (score>=0.5)", s.rule_score >= .5),
                       ("Graph only (score>=0.5)", s.graph_score >= .5),
                       ("ML only (top 10% unusual)", s.ml_score >= .5),
                       ("Combined: Review tier (>=60)", s.tier == "Review"),
                       ("Combined: Monitor+Review (>=30)", s.tier != "Normal")]:
        tp = int((flag & abusive).sum()); fp = int((flag & ~abusive).sum())
        out[name] = {"flagged": int(flag.sum()), "true_pos": tp, "false_pos": fp,
                     "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / abusive.sum(), 3)}
    summary = pd.DataFrame(out).T
    by_scn = s.groupby("scenario").agg(accounts=("risk", "size"),
                                       review=("tier", lambda x: int((x == "Review").sum())),
                                       monitor=("tier", lambda x: int((x == "Monitor").sum())),
                                       rules=("rule_score", lambda x: int((x >= .5).sum())),
                                       graph=("graph_score", lambda x: int((x >= .5).sum())),
                                       ml=("ml_score", lambda x: int((x >= .5).sum())))
    return summary, by_scn
