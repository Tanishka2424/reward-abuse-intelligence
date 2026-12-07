"""Per-account behavioural features over the 30-day window."""
import numpy as np
import pandas as pd


def build_features(tx, users):
    p2m, pay, p2p = (tx[tx.kind == k] for k in ("P2M", "PAYOUT", "P2P"))
    f = pd.DataFrame(index=pd.Index(users, name="account"))
    g = p2m.groupby("src")
    f["n_p2m"], f["spend"], f["reward"] = g.size(), g.amount.sum(), g.reward.sum()
    f["n_merchants"] = g.dst.nunique()

    pair = p2m.groupby(["src", "dst"]).agg(n=("amount", "size"), paid=("amount", "sum")).reset_index()
    f["top_merchant_count"] = pair.groupby("src").n.max()

    back = pay.groupby(["dst", "src"]).amount.sum().rename("recv").reset_index()
    rt = pair.merge(back, left_on=["src", "dst"], right_on=["dst", "src"], how="left", suffixes=("", "_b"))
    rt["back"] = np.minimum(rt.paid, rt.recv.fillna(0))
    f["roundtrip_amt"] = rt.groupby("src").back.sum()

    f["max_per_hour"] = p2m.assign(h=p2m.ts.dt.floor("h")).groupby(["src", "h"]).size().groupby("src").max()
    f["small_share"] = (p2m.amount < 100).groupby(p2m.src).mean()
    f["payout_in"] = pay.groupby("dst").amount.sum()
    f["p2p_out_n"] = p2p.groupby("src").size()
    f["p2p_in_n"] = p2p.groupby("dst").size()
    f["p2p_in_senders"] = p2p.groupby("dst").src.nunique()

    e = p2p.groupby(["src", "dst"]).size().reset_index(name="n")
    m = e.merge(e.rename(columns={"src": "dst", "dst": "src"}), on=["src", "dst"], how="left", suffixes=("", "_r"))
    f["reciprocity"] = m.n_r.notna().groupby(m.src).mean()

    f = f.fillna(0)
    sp = f.spend.replace(0, np.nan)
    f["reward_per_spend"] = (f.reward / sp).fillna(0)
    f["top_merchant_share"] = (f.top_merchant_count / f.n_p2m.replace(0, np.nan)).fillna(0)
    f["roundtrip_ratio"] = (f.roundtrip_amt / sp).fillna(0)
    f["payout_ratio"] = (f.payout_in / sp).fillna(0)
    return f
