"""Layer 2: money-flow graph analysis (NetworkX).

Nodes = users and merchants. Edge u->v = money moved from u to v in the window.
We look for (a) circulation: cycles where roughly the same value goes round and round and at
least one leg is a rewarded merchant payment, and (b) sweep clusters: several accounts that
pay the same merchant repeatedly and then funnel money to one hub account.
"""
import networkx as nx
import pandas as pd

MIN_EDGE_COUNT = 3      # ignore one-off edges when hunting for loops
MIN_CIRCULATION = .6    # min edge value / max edge value around a cycle


def build_graph(tx):
    e = tx.groupby(["src", "dst"]).agg(n=("amount", "size"), amt=("amount", "sum"), kind=("kind", "first")).reset_index()
    G = nx.DiGraph()
    for r in e.itertuples():
        G.add_edge(r.src, r.dst, n=int(r.n), amt=float(r.amt), kind=r.kind)
    return G


def detect(G, users):
    H = nx.DiGraph()
    H.add_edges_from((u, v, d) for u, v, d in G.edges(data=True) if d["n"] >= MIN_EDGE_COUNT)

    score = {u: 0.0 for u in users}
    evidence = {u: [] for u in users}
    cycles = []
    for cyc in nx.simple_cycles(H, length_bound=8):
        edges = [(cyc[i], cyc[(i + 1) % len(cyc)]) for i in range(len(cyc))]
        amts = [H[a][b]["amt"] for a, b in edges]
        circ = min(amts) / max(amts)
        if circ < MIN_CIRCULATION:
            continue
        rewarded = any(H[a][b]["kind"] == "P2M" for a, b in edges)
        path = " -> ".join(list(cyc) + [cyc[0]])
        cycles.append({"path": path, "length": len(cyc), "circulation": round(circ, 2),
                       "rewarded_leg": rewarded, "value": round(min(amts))})
        s = (.7 + .3 * circ) if rewarded else .25
        txt = (f"Circular money flow with a rewarded merchant leg: {path} (circulation {circ:.2f})" if rewarded
               else f"P2P-only loop (no rewarded leg, weak signal): {path}")
        for n in cyc:
            if n in score:
                score[n] = max(score[n], s)
                evidence[n].append(txt)

    clusters = []
    for hub in H.nodes:
        senders = [s for s in H.predecessors(hub) if H[s][hub]["kind"] == "P2P"]
        if len(senders) < 4:
            continue
        shared = {}
        for s in senders:
            for m in G.successors(s):
                if G[s][m]["kind"] == "P2M" and G[s][m]["n"] >= 5:
                    shared.setdefault(m, set()).add(s)
        top = max(shared.items(), key=lambda kv: len(kv[1]), default=None)
        if top and len(top[1]) >= 3:
            members = sorted(top[1] | {hub})
            clusters.append({"hub": hub, "shared_merchant": top[0], "n_accounts": len(members), "members": members})
            txt = (f"Sweep cluster: {len(top[1])} accounts repeatedly pay {top[0]} and funnel money to {hub}")
            for n in members:
                if n in score:
                    score[n] = max(score[n], .85)
                    evidence[n].append(txt)

    out = pd.DataFrame({"graph_score": pd.Series(score), "graph_evidence": pd.Series(evidence)})
    return out, pd.DataFrame(cycles), pd.DataFrame(clusters)


def merchant_watch(tx, merchants):
    """Per merchant: how much of what users paid in was paid back out to the same users."""
    p2m, pay = tx[tx.kind == "P2M"], tx[tx.kind == "PAYOUT"]
    inflow = p2m.groupby(["dst", "src"]).amount.sum().rename("paid").reset_index()
    outflow = pay.groupby(["src", "dst"]).amount.sum().rename("back").reset_index()
    j = inflow.merge(outflow, left_on=["dst", "src"], right_on=["src", "dst"], how="left", suffixes=("", "_o"))
    j["back"] = j.back.fillna(0).clip(upper=j.paid)
    w = j.groupby("dst").agg(received=("paid", "sum"), returned=("back", "sum"),
                             customers=("src", "nunique"),
                             customers_refunded_heavily=("back", lambda s: 0)).reset_index()
    heavy = j.assign(h=(j.back / j.paid >= .5) & (j.paid >= 3000)).groupby("dst").h.sum()
    w["customers_refunded_heavily"] = w.dst.map(heavy).fillna(0).astype(int)
    w["return_ratio"] = (w.returned / w.received).round(3)
    w = w.rename(columns={"dst": "merchant"}).merge(merchants, on="merchant", how="left")
    return w.sort_values(["customers_refunded_heavily", "return_ratio"], ascending=False).reset_index(drop=True)
