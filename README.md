# Reward Abuse Intelligence (prototype)

Hybrid detector for reward abuse in a UPI/card rewards programme. SIMULATED data only.

## Run
    pip install -r requirements.txt
    python run_pipeline.py 7        # terminal report: detection summary, cycles, clusters, merchants
    streamlit run app.py            # dashboard (use this for the demo)
    uvicorn api:app --reload        # optional scoring API, docs at /docs

## Layout
    rai/data_gen.py   synthetic month of transactions + planted abuse + hard negatives
    rai/features.py   per-account behavioural features
    rai/rules.py      Layer 1: 5 transparent rules with reason codes
    rai/graph.py      Layer 2: money-flow graph (circulation cycles, sweep clusters, merchant watch)
    rai/ml.py         Layer 3: Isolation Forest (unsupervised)
    rai/scoring.py    noisy-OR combination -> 0-100 risk, Normal / Monitor / Review
    rai/pipeline.py   run + analyze + evaluate
    rai/live.py       live demo: injects one attack into a clean month
    app.py, api.py    Streamlit dashboard, FastAPI endpoints

## Not built (do not claim)
XGBoost classifier, PostgreSQL, Docker, real-time streaming, any real data.
