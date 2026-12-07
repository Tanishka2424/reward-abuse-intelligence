"""Live-demo helper: inject ONE abuse scenario into an otherwise clean month of traffic."""
import numpy as np
import pandas as pd
from .data_gen import _ts

SCENARIOS = {
    "Pay and get refunded": "Customers pay a merchant who gives almost all the money back, so they keep the reward points.",
    "Money going in circles": "A small group passes the same money around in a loop, and every round earns reward points.",
    "Tiny payments again and again": "A few accounts make 80-100 tiny payments in short bursts at one merchant that gives high rewards.",
    "Many accounts, one boss": "6 accounts earn rewards at the same shops, then send the money to one main account.",
}


def inject(tx, accounts, merchants, scenario, seed=0, stealth=0.0):
    """stealth 0..1: 0 = obvious attacker, 1 = attacker deliberately hiding from the detector."""
    rng = np.random.default_rng(seed)
    rate = dict(zip(merchants.merchant, merchants.reward_rate))
    base = [m for m in merchants.merchant if int(m[1:]) < 60]
    shells = [m for m in merchants.merchant if int(m[1:]) >= 60]
    high = [m for m in base if rate[m] >= .08]
    clean = accounts[accounts.scenario == "normal"].account.tolist()
    rows, bad, bad_m = [], [], {}

    def add(ts, src, dst, amt, kind):
        amt = float(max(1, round(float(amt))))
        rows.append((ts, src, dst, amt, kind, round(amt * rate[dst], 2) if kind == "P2M" else 0.0))

    def pick(k):
        got = [str(x) for x in rng.choice(clean, k, replace=False)]
        bad.extend(got)
        return got

    if scenario == "Pay and get refunded":
        m = str(rng.choice(high)); bad_m[m] = "pay_and_refund"
        for u in pick(6):
            for t in _ts(rng, int(rng.integers(8, 15))):
                amt = int(rng.integers(5, 30)) * 100
                add(t, u, m, amt, "P2M")
                back = float(np.clip(.96 - .66 * stealth + rng.normal(0, .02), .2, .99))   # share the merchant returns
                add(t + pd.Timedelta(hours=float(rng.uniform(1, 10))), m, u, amt * back, "PAYOUT")
    elif scenario == "Money going in circles":
        us, sh = pick(4), shells[:4]
        for s in sh:
            bad_m[s] = "money_circle"
        for _ in range(int(rng.integers(10, 16))):
            t0 = _ts(rng, 1)[0]; amt = int(rng.integers(8, 40)) * 100
            keep = .97 - .35 * stealth   # share of the money that survives each hop
            for i in range(4):
                a = amt * (keep ** (2 * i))
                add(t0 + pd.Timedelta(hours=3 * i), us[i], sh[i], a, "P2M")
                add(t0 + pd.Timedelta(hours=3 * i + 1), sh[i], us[(i + 1) % 4], a * keep, "PAYOUT")
    elif scenario == "Tiny payments again and again":
        m = str(rng.choice(high))
        burst = max(1, int(round(12 - 10.5 * stealth)))          # payments per burst
        total = int(round(100 - 55 * stealth))                    # payments per account
        for u in pick(3):
            for _ in range(max(1, int(total * rng.uniform(.8, 1.2)) // burst)):
                t0 = _ts(rng, 1)[0]
                for _ in range(burst):
                    add(t0 + pd.Timedelta(minutes=float(rng.uniform(0, 50))), u, m, rng.integers(20, 80), "P2M")
    else:  # Many accounts, one boss
        people = pick(7); hub, mules = people[0], people[1:]
        ms = [str(x) for x in rng.choice(high, 2, replace=False)]
        for u in mules:
            for t in _ts(rng, int(rng.integers(15, 25))):
                add(t, u, str(rng.choice(ms)), rng.integers(200, 900), "P2M")
            for t in _ts(rng, max(1, int(round(5 - 3.5 * stealth)))):   # fewer sweeps = harder to see
                add(t, u, hub, rng.integers(300, 1500), "P2P")

    new = pd.DataFrame(rows, columns=["ts", "src", "dst", "amount", "kind", "reward"])
    out = pd.concat([tx.drop(columns="txn_id"), new]).sort_values("ts").reset_index(drop=True)
    out.insert(0, "txn_id", [f"T{i:06d}" for i in range(len(out))])
    acc = accounts.copy()
    acc.loc[acc.account.isin(bad), ["scenario", "is_abusive"]] = [scenario, 1]
    m2 = merchants.copy()
    m2["colluding"] = m2.merchant.map(lambda x: bad_m.get(x, m2.set_index("merchant").colluding.get(x, "")))
    return out, acc, m2, bad, len(new), float(new.reward.sum())
