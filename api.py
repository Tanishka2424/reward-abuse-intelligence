"""Minimal scoring API. Run: uvicorn api:app --reload   (docs at /docs)"""
from fastapi import FastAPI, HTTPException
from rai.pipeline import run

app = FastAPI(title="Reward Abuse Intelligence API (prototype, simulated data)")
_res = run(seed=7)
_S = _res["scored"]


@app.get("/health")
def health():
    return {"status": "ok", "accounts": len(_S)}


@app.get("/queue")
def queue(tier: str = "Review", limit: int = 20):
    q = _S[_S.tier == tier].sort_values("risk", ascending=False).head(limit)
    return [{"account": i, "risk": round(r.risk, 1), "tier": str(r.tier), "reasons": r.reasons} for i, r in q.iterrows()]


@app.get("/account/{account_id}")
def account(account_id: str):
    if account_id not in _S.index:
        raise HTTPException(404, "unknown account")
    r = _S.loc[account_id]
    return {"account": account_id, "risk": round(r.risk, 1), "tier": str(r.tier),
            "layers": {"rules": r.rule_score, "graph": r.graph_score, "ml": round(r.ml_score, 2)},
            "reasons": r.reasons}
