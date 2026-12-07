import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from rai.pipeline import run, evaluate, analyze
from rai.live import inject, SCENARIOS

st.set_page_config(page_title="Reward Abuse Intelligence", layout="wide")


@st.cache_data(show_spinner="Generating synthetic data and running all three layers...")
def load(seed):
    res = run(seed=seed)
    summary, by_scn = evaluate(res["scored"])
    return res, summary, by_scn


@st.cache_data(show_spinner="Building a clean month of traffic...")
def load_clean(seed):
    return run(seed=seed, include_abuse=False)


@st.cache_data(show_spinner="Injecting the attack and re-scoring all accounts...")
def live_run(scenario, seed, stealth=0.0):
    base = load_clean(seed)
    acc = base["scored"][["scenario", "is_abusive"]].reset_index()
    tx2, acc2, m2, bad, n_new, atk_reward = inject(base["tx"], acc, base["merchants"], scenario, seed=3, stealth=stealth)
    return analyze(tx2, acc2, m2, seed), bad, n_new, atk_reward


def draw_graph(G, acc, highlight=(), cycles=None, clusters=None):
    """Draw the account, its biggest neighbours, and any ring / cluster it belongs to."""
    H = nx.DiGraph([(u, v, d) for u, v, d in G.edges(data=True) if d["n"] >= 2])
    if acc not in H:
        st.info("No repeated money-flow edges around this account.")
        return
    nodes, loop_edges = {acc}, set()
    nbrs = sorted(set(H.successors(acc)) | set(H.predecessors(acc)),
                  key=lambda v: -(H[acc][v]["n"] if H.has_edge(acc, v) else H[v][acc]["n"]))
    nodes |= set(nbrs[:6])
    if cycles is not None and len(cycles):
        for p in cycles[cycles.rewarded_leg].path:
            ring = p.split(" -> ")[:-1]
            if acc in ring:
                nodes |= set(ring)
                loop_edges |= {(ring[k], ring[(k + 1) % len(ring)]) for k in range(len(ring))}
    if clusters is not None and len(clusters):
        for _, c in clusters.iterrows():
            if acc in c.members:
                nodes |= set(c.members) | {c.shared_merchant}
    sub = H.subgraph(nodes)
    pos = nx.spring_layout(sub, seed=3, k=1.2)
    ex, ey, rx, ry = [], [], [], []
    for u, v in sub.edges:
        tgt = (rx, ry) if (u, v) in loop_edges else (ex, ey)
        tgt[0].extend([pos[u][0], pos[v][0], None]); tgt[1].extend([pos[u][1], pos[v][1], None])
    colors = ["#d1495b" if (n == acc or n in highlight) else ("#2e86ab" if n.startswith("M") else "#9aa5b1") for n in sub.nodes]
    fig = go.Figure([go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=.8, color="#888"), hoverinfo="none"),
                     go.Scatter(x=rx, y=ry, mode="lines", line=dict(width=3, color="#d1495b"), hoverinfo="none"),
                     go.Scatter(x=[pos[n][0] for n in sub.nodes], y=[pos[n][1] for n in sub.nodes],
                                mode="markers+text", text=list(sub.nodes), textposition="top center",
                                marker=dict(size=14, color=colors))])
    fig.update_layout(title="Money flow around this account (red = flagged accounts and the loop, blue = shops)",
                      showlegend=False, xaxis_visible=False, yaxis_visible=False, height=460)
    st.plotly_chart(fig, width="stretch")


st.title("Reward Abuse Intelligence (prototype)")
st.caption("SIMULATED data. Rewards are modelled as earned only on payments to affiliated merchants (1-12%). "
           "Decision support for human reviewers, not auto-blocking.")
seed = st.sidebar.number_input("Random seed (new simulated month)", 1, 9999, 7)
res, summary, by_scn = load(int(seed))
S, tx, G = res["scored"], res["tx"], res["G"]

tab0, tab1, tab2, tab3, tab4 = st.tabs(["Live demo", "Overview", "Review queue", "Investigate account", "Merchants & evaluation"])

with tab1:
    c = st.columns(5)
    c[0].metric("Transactions", f"{len(tx):,}")
    c[1].metric("Accounts", f"{len(S):,}")
    c[2].metric("Review", int((S.tier == "Review").sum()))
    c[3].metric("Monitor", int((S.tier == "Monitor").sum()))
    c[4].metric("Reward Rs held by Review tier", f"{S[S.tier == 'Review'].reward.sum():,.0f}",
                f"{S[S.tier == 'Review'].reward.sum() / max(1, tx.reward.sum()):.1%} of all rewards")
    left, right = st.columns(2)
    left.plotly_chart(px.histogram(S, x="risk", nbins=40, color="tier", title="Risk score distribution",
                                   color_discrete_map={"Normal": "#9aa5b1", "Monitor": "#f0a202", "Review": "#d1495b"}),
                      width="stretch")
    rr = S[S.tier == "Review"].groupby("scenario").size().reset_index(name="accounts")
    right.plotly_chart(px.bar(rr, x="scenario", y="accounts", title="Review tier by planted scenario (labels from our own generator)"),
                       width="stretch")
    st.subheader("Why three layers? Each catches something the others miss")
    att = [i for i in by_scn.index if i not in ("normal", "legit_repeat", "legit_friends")]
    frac = by_scn.loc[att, ["rules", "graph", "ml"]].div(by_scn.loc[att, "accounts"], axis=0)
    frac.columns = ["Rules", "Graph", "ML anomaly"]
    hm = px.imshow(frac, text_auto=".0%", color_continuous_scale="Reds", zmin=0, zmax=1, aspect="auto",
                   title="Share of each attack's accounts flagged by each layer")
    st.plotly_chart(hm, width="stretch")
    st.dataframe(by_scn, width="stretch")
    st.caption("Counts = accounts per planted scenario flagged by each layer (score >= 0.5) or placed in each tier.")

with tab2:
    tiers = st.multiselect("Tiers", ["Review", "Monitor"], default=["Review"])
    sort_by = st.radio("Sort by", ["risk", "reward"], horizontal=True,
                       format_func=lambda x: "Risk score" if x == "risk" else "Reward Rs earned (money at stake)")
    q = S[S.tier.isin(tiers)].sort_values(sort_by, ascending=False)
    st.metric("Reward Rs earned by accounts in this list", f"{q.reward.sum():,.0f}")
    show = q[["risk", "tier", "reward", "rule_score", "graph_score", "ml_score", "n_p2m", "spend"]].round(2)
    show["top_reason"] = q.reasons.map(lambda r: (r[0][:110] if r else ""))
    st.dataframe(show, width="stretch", height=480)
    st.download_button("Download queue (CSV)", show.to_csv().encode(), "review_queue.csv")

with tab3:
    default = S[S.tier == "Review"].sort_values("risk", ascending=False).index[0]
    acc = st.selectbox("Account", S.sort_values("risk", ascending=False).index.tolist(),
                       index=S.sort_values("risk", ascending=False).index.get_loc(default))
    r = S.loc[acc]
    a, b = st.columns([1, 1])
    with a:
        st.metric("Risk score", f"{r.risk:.0f} / 100", r.tier)
        comp = pd.DataFrame({"layer": ["Rules", "Graph", "ML anomaly"], "score": [r.rule_score, r.graph_score, r.ml_score]})
        st.plotly_chart(px.bar(comp, x="score", y="layer", orientation="h", range_x=[0, 1], title="Layer scores"),
                        width="stretch")
        st.markdown("**Reasons**")
        for x in (r.reasons or ["No signal fired."]):
            st.write("- " + x)
        st.caption(f"Planted scenario (ground truth, simulation only): {r.scenario}")
    with b:
        draw_graph(G, acc, cycles=res['cycles'], clusters=res['clusters'])
        st.dataframe(tx[(tx.src == acc) | (tx.dst == acc)].tail(15), width="stretch")

with tab4:
    st.subheader("Merchants under watch (merchant-side collusion)")
    mw = res["merchant_watch"].head(10)
    st.dataframe(mw[["merchant", "reward_rate", "received", "returned", "return_ratio", "customers_refunded_heavily", "colluding"]],
                 width="stretch")
    st.subheader("Evaluation on simulated data")
    st.dataframe(summary, width="stretch")
    st.warning("These numbers measure how well the pipeline finds patterns WE planted, with thresholds chosen by us. "
               "They are a sanity check, not evidence of real-world accuracy. Real validation needs labelled "
               "cases from Sarvatra's reward programme.")
    st.subheader("Detected cycles and sweep clusters")
    st.dataframe(res["cycles"][res["cycles"].rewarded_leg] if len(res["cycles"]) else res["cycles"], width="stretch")
    st.dataframe(res["clusters"], width="stretch")


with tab0:
    st.subheader("Live demo: attack a clean month and watch the system react")
    st.markdown("**Step 1.** This is a clean month (normal customers, no attack). **Step 2.** Pick an attack and inject it. "
                "**Step 3.** All accounts are re-scored and the attackers should appear in the Review tier, with reasons.")
    base = load_clean(int(seed))
    bs = base["scored"]
    scenario = st.selectbox("Attack to inject", list(SCENARIOS))
    st.caption(SCENARIOS[scenario])
    sneaky = st.select_slider("How hard is the attacker trying to hide?", options=[0, 25, 50, 75, 100], value=0,
                              format_func=lambda x: {0: "Not hiding (0%)", 25: "A little (25%)", 50: "Quite a lot (50%)",
                                                     75: "Very careful (75%)", 100: "Maximum (100%)"}[x])
    c1, c2 = st.columns(2)
    if c1.button("Inject attack", type="primary"):
        st.session_state["live_scn"] = scenario
    if c2.button("Reset to clean month"):
        st.session_state.pop("live_scn", None)

    scn = st.session_state.get("live_scn")
    if scn:
        res2, bad, n_new, atk_reward = live_run(scn, int(seed), sneaky / 100)
        S2 = res2["scored"]
        st.success(f"Injected '{scn}': {n_new} new transactions across {len(bad)} accounts.")
        m = st.columns(4)
        m[0].metric("Transactions", f"{len(res2['tx']):,}", f"+{n_new}")
        m[1].metric("In Review tier", int((S2.tier == "Review").sum()), int((S2.tier == "Review").sum() - (bs.tier == "Review").sum()))
        m[2].metric("Attackers caught (Review)", f"{int((S2.loc[bad].tier == 'Review').sum())} / {len(bad)}")
        m[3].metric("Innocent accounts in Review", int(((S2.tier == "Review") & ~S2.index.isin(bad)).sum()))
        tb = S2.loc[bad]
        n_rev = int((tb.tier == "Review").sum()); n_mon = int((tb.tier == "Monitor").sum()); n_miss = len(bad) - n_rev - n_mon
        st.metric("Reward Rs farmed by this attack", f"{atk_reward:,.0f}",
                  f"Rs {tb[tb.tier == 'Review'].reward.sum():,.0f} sits with accounts we put in Review (their whole month)")
        if sneaky and (n_mon or n_miss):
            st.warning(f"Attacker hiding level {sneaky}%: {n_rev} caught, {n_mon} only in Monitor, {n_miss} missed completely.")
        t = S2.loc[bad, ["risk", "tier", "rule_score", "graph_score", "ml_score"]].copy()
        t.insert(0, "risk_before", bs.loc[bad, "risk"].round(1))
        t["risk"] = t.risk.round(1)
        t["why"] = S2.loc[bad].reasons.map(lambda r: r[0][:130] if r else "")
        st.dataframe(t.sort_values("risk", ascending=False), width="stretch")
        ba = pd.concat([t[["risk_before"]].rename(columns={"risk_before": "risk"}).assign(when="Before attack"),
                        t[["risk"]].assign(when="After attack")]).reset_index().rename(columns={"index": "account"})
        fig_ba = px.bar(ba, x="account", y="risk", color="when", barmode="group", range_y=[0, 100],
                        color_discrete_map={"Before attack": "#9aa5b1", "After attack": "#d1495b"},
                        title="Risk score of the attacking accounts: before vs after")
        fig_ba.add_hline(y=60, line_dash="dash", annotation_text="Review line (60)")
        st.plotly_chart(fig_ba, width="stretch")
        who = st.selectbox("Open one attacker", bad)
        a_, b_ = st.columns(2)
        with a_:
            st.markdown("**All reasons the system gives a human reviewer**")
            for x in S2.loc[who].reasons or ["No signal fired."]:
                st.write("- " + x)
        with b_:
            draw_graph(res2["G"], who, highlight=bad, cycles=res2["cycles"], clusters=res2["clusters"])
        tl = res2["tx"][(res2["tx"].src == who) | (res2["tx"].dst == who)].copy()

        def _lab(r):
            if r.kind == "P2M":
                return "Paid a shop"
            if r.kind == "PAYOUT":
                return "Got money from a shop"
            return "Sent to a person" if r.src == who else "Got from a person"
        tl["what"] = tl.apply(_lab, axis=1)
        fig_tl = px.scatter(tl, x="ts", y="amount", color="what", log_y=True, hover_data=["src", "dst"],
                            title=f"{who}: every transaction over the month (bursts, refunds and sweeps show up as patterns)")
        fig_tl.update_traces(marker=dict(size=7))
        st.plotly_chart(fig_tl, width="stretch")
    else:
        st.metric("Accounts in Review tier (clean month)", int((bs.tier == "Review").sum()))
        st.info("Nothing flagged yet. Choose an attack and press **Inject attack**.")

with tab0:
    st.divider()
    st.subheader("Stress test: how sneaky can this attack get before we stop seeing it?")
    if st.button("Run stress test for the attack selected above"):
        rows = []
        for lvl in [0, 25, 50, 75, 100]:
            r_, b_, _, _ = live_run(scenario, int(seed), lvl / 100)
            t_ = r_["scored"].loc[b_].tier
            rows.append({"hiding level %": lvl, "caught (Review)": int((t_ == "Review").sum()),
                         "only Monitor": int((t_ == "Monitor").sum()), "missed": int((t_ == "Normal").sum())})
        st.session_state["stress"] = (scenario, pd.DataFrame(rows))
    if "stress" in st.session_state:
        nm, df_ = st.session_state["stress"]
        st.markdown(f"**{nm}**")
        st.plotly_chart(px.bar(df_, x="hiding level %", y=["caught (Review)", "only Monitor", "missed"], barmode="stack",
                               color_discrete_map={"caught (Review)": "#d1495b", "only Monitor": "#f0a202", "missed": "#9aa5b1"}),
                        width="stretch")
        st.caption("Where the red bars shrink is where the detector stops being confident about this attack. Thresholds here are "
                   "fixed and hand-set, so a determined attacker who knows them can slip under. That is a real limitation, not a bug.")
