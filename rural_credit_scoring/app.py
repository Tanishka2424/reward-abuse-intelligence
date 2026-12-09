import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from credit_scoring.data import demo_name_for_borrower, generate_synthetic_data
from credit_scoring.features import FEATURE_COLUMNS, FEATURE_LABELS, build_borrower_features
from credit_scoring.model import feature_sensitivity, train_and_score

st.set_page_config(page_title="Rural Credit Scoring", page_icon="🌾", layout="wide")


@st.cache_data(show_spinner="Generating fictional financial activity...")
def load_prototype_data(n_borrowers: int, seed: int):
    transactions, repayment_history, outcomes = generate_synthetic_data(
        n_borrowers=n_borrowers, seed=seed
    )
    features = build_borrower_features(transactions, repayment_history)
    model, scores, metrics, portfolio_medians = train_and_score(
        features, outcomes, seed
    )
    return transactions, repayment_history, features, scores, model, metrics, portfolio_medians


st.title("AI-Based Credit Scoring for Rural Borrowers")
st.caption(
    "Proof of concept • Fictional, synthetic data only • Decision support demonstration"
)
st.warning(
    "This prototype is not validated for lending decisions. Do not use its scores to "
    "approve or deny credit. Keep final decisions with qualified human reviewers."
)

with st.sidebar:
    st.header("Demo controls")
    borrower_count = st.slider("Synthetic borrowers", 300, 2000, 800, step=100)
    seed = st.number_input("Random seed", min_value=1, max_value=9999, value=7)
    if st.button("Regenerate synthetic data"):
        load_prototype_data.clear()

(
    transactions,
    repayment_history,
    features,
    scores,
    model,
    metrics,
    portfolio_medians,
) = load_prototype_data(borrower_count, int(seed))
dashboard = features.merge(scores, on="borrower_id", validate="one_to_one")
dashboard.insert(
    1,
    "demo_name",
    dashboard["borrower_id"].map(demo_name_for_borrower),
)
reliable_cases = dashboard[
    dashboard["on_time_repayment_rate"] >= 0.75
].sort_values(
    ["income_consistency", "on_time_repayment_rate"],
    ascending=[False, False],
)
if reliable_cases.empty:
    reliable_cases = dashboard.sort_values(
        ["income_consistency", "on_time_repayment_rate"],
        ascending=[False, False],
    )
variable_cases = dashboard[
    dashboard["on_time_repayment_rate"] >= 0.75
].sort_values(
    ["income_consistency", "on_time_repayment_rate"],
    ascending=[True, False],
)
if variable_cases.empty:
    variable_cases = dashboard.sort_values(
        ["income_consistency", "on_time_repayment_rate"],
        ascending=[True, False],
    )
late_cases = dashboard.sort_values(
    ["on_time_repayment_rate", "average_days_late"],
    ascending=[True, False],
)
used_case_ids = set()


def pick_demo_case(candidates):
    for candidate_id in candidates["borrower_id"]:
        if candidate_id not in used_case_ids:
            used_case_ids.add(candidate_id)
            return candidate_id
    for candidate_id in dashboard["borrower_id"]:
        if candidate_id not in used_case_ids:
            used_case_ids.add(candidate_id)
            return candidate_id
    return dashboard.iloc[0]["borrower_id"]


guided_cases = [
    (
        "Steady income and repayments",
        "Highest income consistency among borrowers with a strong on-time history.",
        pick_demo_case(reliable_cases),
    ),
    (
        "Variable income, steady repayments",
        "Shows that income variation and repayment history are different signals.",
        pick_demo_case(variable_cases),
    ),
    (
        "Late or missed repayments",
        "Selected for a lower on-time rate and more days late in this sample.",
        pick_demo_case(late_cases),
    ),
]

overview_tab, borrower_tab, methodology_tab = st.tabs(
    ["Portfolio overview", "Borrower assessment", "Methodology & data"]
)

with overview_tab:
    first, second, third, fourth = st.columns(4)
    first.metric("Synthetic borrowers", f"{len(dashboard):,}")
    second.metric("Transactions generated", f"{len(transactions):,}")
    second_sub = "6 months of fictional activity"
    second.caption(second_sub)
    third.metric("Average illustrative score", f"{dashboard['credit_score'].mean():.0f}")
    fourth.metric(
        "Stronger-profile estimate",
        f"{(dashboard['assessment'] == 'Stronger profile').mean():.1%}",
    )

    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            dashboard,
            x="credit_score",
            color="assessment",
            nbins=30,
            title="Illustrative score distribution",
            color_discrete_map={
                "Needs review": "#d1495b",
                "Moderate": "#f0a202",
                "Stronger profile": "#2a9d8f",
            },
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        importance = pd.DataFrame(
            {
                "feature": [FEATURE_LABELS[name] for name in FEATURE_COLUMNS],
                "importance": model.feature_importances_,
            }
        ).sort_values("importance", ascending=True)
        fig = px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            title="Model feature importance (global)",
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Synthetic holdout evaluation")
    st.caption(
        "The model is tested on generated outcomes from the same simulator. "
        "These metrics are not evidence of real-world accuracy."
    )
    metric_columns = st.columns(4)
    for column, (name, value) in zip(metric_columns, metrics.items()):
        column.metric(name.replace("_", " ").title(), f"{value:.3f}")

    table = dashboard[
        [
            "demo_name",
            "borrower_id",
            "credit_score",
            "assessment",
            "repayment_likelihood",
        ]
    ].sort_values("credit_score", ascending=False)
    st.subheader("Portfolio score list")
    st.dataframe(
        table.style.format({"repayment_likelihood": "{:.1%}"}),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download synthetic portfolio (CSV)",
        table.to_csv(index=False).encode("utf-8"),
        file_name="synthetic_credit_scores.csv",
        mime="text/csv",
    )

with borrower_tab:
    st.subheader("Guided synthetic borrower cases")
    st.caption(
        "These examples are selected from this generated sample to make comparisons "
        "easier. The descriptions are demo labels, not eligibility rules."
    )
    case_columns = st.columns(3)
    for column, (case_title, case_description, case_id) in zip(
        case_columns, guided_cases
    ):
        case = dashboard.loc[dashboard["borrower_id"].eq(case_id)].iloc[0]
        with column:
            st.markdown(f"**{case_title}**")
            st.caption(f"{case['demo_name']} ({case_id})")
            st.metric("Illustrative score", f"{case['credit_score']} / 850")
            st.write(
                f"Income consistency: {case['income_consistency']:.0%}  \n"
                f"On-time repayments: {case['on_time_repayment_rate']:.0%}"
            )
            st.caption(case_description)
            if st.button("Inspect this borrower", key=f"inspect-{case_id}"):
                st.session_state["borrower_selector"] = case_id
                st.rerun()

    selected_id = st.selectbox(
        "Choose a fictional borrower",
        dashboard.sort_values("credit_score", ascending=False)["borrower_id"].tolist(),
        format_func=lambda borrower_id: (
            f"{demo_name_for_borrower(borrower_id)} ({borrower_id})"
        ),
        key="borrower_selector",
    )
    selected = dashboard.loc[dashboard["borrower_id"].eq(selected_id)].iloc[0]
    st.subheader(f"{selected['demo_name']} · {selected_id}")
    st.caption("Demo name is for display only and is not used by the scoring model.")
    left, right = st.columns([1, 2])
    with left:
        st.metric("Illustrative score", f"{selected['credit_score']} / 850")
        st.metric("Assessment band", selected["assessment"])
        st.metric(
            "Estimated repayment likelihood",
            f"{selected['repayment_likelihood']:.1%}",
        )
        st.caption("An estimate for demonstration only; not a loan approval decision.")

    borrower_features = features.loc[features["borrower_id"].eq(selected_id)].iloc[0]
    sensitivity = feature_sensitivity(model, borrower_features, portfolio_medians)
    sensitivity["factor"] = sensitivity["feature"].map(FEATURE_LABELS)
    sensitivity["direction"] = sensitivity["impact"].map(
        lambda value: "Supports estimate" if value > 0.005 else (
            "Lowers estimate" if value < -0.005 else "Small modeled change"
        )
    )
    sensitivity["score change"] = sensitivity["impact"].map(
        lambda value: f"{value:+.1%}"
    )
    with right:
        st.subheader("Factors to review")
        st.caption(
            "Single-feature sensitivity versus the synthetic portfolio median. "
            "This is an illustrative model sensitivity check, not a causal explanation."
        )
        st.dataframe(
            sensitivity[["factor", "direction", "score change"]].head(5),
            width="stretch",
            hide_index=True,
        )

    st.subheader("Borrower financial activity")
    transaction_view = transactions.loc[
        transactions["borrower_id"].eq(selected_id)
    ].sort_values("date", ascending=False)
    history_view = repayment_history.loc[
        repayment_history["borrower_id"].eq(selected_id)
    ].sort_values("month", ascending=False)
    monthly_activity = (
        transaction_view.assign(
            month=transaction_view["date"].dt.to_period("M").dt.to_timestamp(),
            cash_flow=lambda frame: frame["amount"].where(
                ~frame["transaction_type"].isin(["withdrawal", "repayment"]),
                -frame["amount"],
            ),
        )
        .groupby(["month", "transaction_type"], as_index=False)["cash_flow"]
        .sum()
    )
    st.markdown("**Monthly cash-flow timeline**")
    st.caption(
        "Synthetic inflows are positive; withdrawals and repayments are negative. "
        "This chart summarizes activity and is not a bank balance."
    )
    cashflow_fig = px.bar(
        monthly_activity,
        x="month",
        y="cash_flow",
        color="transaction_type",
        barmode="relative",
        labels={
            "month": "Month",
            "cash_flow": "Transaction total (synthetic currency units)",
            "transaction_type": "Activity",
        },
        title="Monthly income, deposits, withdrawals, and repayments",
    )
    cashflow_fig.add_hline(y=0, line_color="#777", line_width=1)
    st.plotly_chart(cashflow_fig, width="stretch")
    activity_col, history_col = st.columns(2)
    with activity_col:
        st.markdown("**Synthetic transaction records**")
        st.dataframe(transaction_view, width="stretch", hide_index=True)
    with history_col:
        st.markdown("**Synthetic repayment history**")
        st.dataframe(history_view, width="stretch", hide_index=True)

with methodology_tab:
    st.subheader("Prototype workflow")
    st.markdown(
        "1. Generate fictional income, deposits, withdrawals, and installment history.\n"
        "2. Aggregate transaction activity into borrower-level financial features.\n"
        "3. Train a random-forest classifier to estimate a simulated future repayment outcome.\n"
        "4. Convert its estimated likelihood to an illustrative 300–850 score.\n"
        "5. Show portfolio feature importance and borrower-level sensitivity comparisons."
    )
    st.subheader("What determines the simulated assessment?")
    st.markdown(
        "The generated repayment outcome is based on a hand-designed formula using "
        "on-time repayment rate, income consistency, payment coverage, withdrawals "
        "relative to inflows, and average days late. The random-forest model learns "
        "patterns from those generated examples. This is not a set of official lending "
        "rules: the formula weights and the 55% / 75% assessment cutoffs are demo "
        "choices, not industry, bureau, or regulatory standards."
    )
    st.caption(
        "The demo name is only a display label. Names and borrower IDs are excluded "
        "from the model features."
    )
    st.caption(
        "The guided case descriptions are selected from the current synthetic sample "
        "using feature rankings; they are not fixed borrower categories or lending rules."
    )
    st.subheader("Features used")
    feature_table = pd.DataFrame(
        {
            "feature": [FEATURE_LABELS[name] for name in FEATURE_COLUMNS],
            "value_example": [round(float(selected[name]), 3) for name in FEATURE_COLUMNS],
        }
    )
    st.dataframe(feature_table, width="stretch", hide_index=True)
    st.info(
        "No real borrower records are read or uploaded. The outcomes and evaluation "
        "metrics are synthetic and should not be interpreted as lending evidence. "
        "Before any future real-data research, obtain appropriate consent, anonymize "
        "records, assess fairness and privacy, and validate with domain experts."
    )
