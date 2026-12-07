"""Synthetic transaction generator for the Reward Abuse Intelligence prototype.

ASSUMED REWARD MODEL (from Sarvatra's public description of Sarvatra Rewards):
points are earned only when a user pays an affiliated MERCHANT by UPI / RuPay debit,
at a merchant-specific rate of roughly 1-12%. Person-to-person (P2P) transfers earn nothing.
Money can flow back to users as merchant PAYOUTs (refunds / collusive pay-backs).

Everything here is SIMULATED. Labels exist only so we can measure the pipeline; they come
from our own generator, so results show the pipeline works on the patterns we planted,
not that it would work on real traffic.
"""
import numpy as np
import pandas as pd

START = pd.Timestamp("2026-11-01")
DAYS = 30


def _ts(rng, n):
    days = rng.integers(0, DAYS, n)
    hours = np.clip(rng.normal(14, 4.5, n), 6, 23.5)
    return list(START + pd.to_timedelta(days, unit="D") + pd.to_timedelta(hours, unit="h"))


def generate(seed=7, n_users=1500, n_merchants=60, include_abuse=True):
    rng = np.random.default_rng(seed)
    users = [f"U{i:04d}" for i in range(n_users)]
    base_m = [f"M{i:03d}" for i in range(n_merchants)]
    shells = [f"M{n_merchants + i:03d}" for i in range(12)]  # extra merchants used by circular rings
    merchants = base_m + shells

    n_high = 15
    rates = np.concatenate([
        rng.choice([.12, .10, .08], n_high),
        rng.choice([.01, .02, .03, .05], n_merchants - n_high, p=[.3, .3, .25, .15]),
    ])
    rates = rng.permutation(rates)
    rate = dict(zip(base_m, rates))
    for s in shells:
        rate[s] = float(rng.choice([.10, .12]))
    high_all = [m for m in base_m if rate[m] >= .08]
    low_all = [m for m in base_m if rate[m] <= .03]
    high_pool = list(high_all)

    pop = 1 / np.arange(1, n_merchants + 1) ** 0.8
    pop = pop / pop.sum()
    base_arr = np.array(base_m)

    rows = []

    def add(ts, src, dst, amt, kind):
        amt = float(max(1, round(float(amt))))
        reward = round(amt * rate[dst], 2) if kind == "P2M" else 0.0
        rows.append((ts, src, dst, amt, kind, reward))

    label = {}      # user -> (scenario, is_abusive)
    colluding = {}  # merchant -> scenario
    pool = list(rng.permutation(users))

    def take(k):
        out = pool[:k]
        del pool[:k]
        return out

    # ---------- normal behaviour (everyone) ----------
    for u in users:
        favs = rng.choice(base_arr, size=int(rng.integers(3, 7)), replace=False, p=pop)
        for t in _ts(rng, int(rng.poisson(22))):
            m = str(rng.choice(favs)) if rng.random() < .7 else str(rng.choice(base_arr, p=pop))
            amt = rng.lognormal(np.log(350), .8)
            add(t, u, m, amt, "P2M")
            if rng.random() < .02:  # ordinary refund
                add(t + pd.Timedelta(days=int(rng.integers(1, 4))), m, u, amt, "PAYOUT")
        for t in _ts(rng, int(rng.poisson(4))):
            v = str(rng.choice(users))
            if v != u:
                add(t, u, v, rng.lognormal(np.log(600), .9), "P2P")

    # ---------- hard negatives (legit but look odd) ----------
    for u in take(int(.04 * n_users)):  # daily tea / milk stall customers
        label[u] = ("legit_repeat", 0)
        m = str(rng.choice(low_all))
        for d in range(DAYS):
            if rng.random() < .9:
                add(START + pd.Timedelta(days=d) + pd.Timedelta(hours=float(rng.normal(8, .7))),
                    u, m, rng.integers(15, 60), "P2M")
    fr = take(int(.06 * n_users))  # friends splitting bills
    for a, b in zip(fr[::2], fr[1::2]):
        label[a] = label[b] = ("legit_friends", 0)
        for t in _ts(rng, int(rng.integers(5, 10))):
            s, d = (a, b) if rng.random() < .5 else (b, a)
            add(t, s, d, rng.lognormal(np.log(500), .5), "P2P")

    if include_abuse:
        # ---------- planted abuse ----------
        # A) merchant round-tripping: users pay a high-reward merchant, merchant pays ~all of it back
        for _ in range(3):
            m = high_pool.pop(int(rng.integers(len(high_pool))))
            colluding[m] = "pay_and_refund"
            for u in take(6):
                label[u] = ("pay_and_refund", 1)
                for t in _ts(rng, int(rng.integers(8, 15))):
                    amt = int(rng.integers(5, 30)) * 100
                    add(t, u, m, amt, "P2M")
                    add(t + pd.Timedelta(hours=float(rng.uniform(1, 10))), m, u, amt * rng.uniform(.94, .99), "PAYOUT")

        # B) circular flow through shell merchants: U0->S0->U1->S1->U2->S2->U3->S3->U0
        for c in range(3):
            us, sh = take(4), shells[c * 4:(c + 1) * 4]
            for u in us:
                label[u] = ("money_circle", 1)
            for s in sh:
                colluding[s] = "money_circle"
            for _ in range(int(rng.integers(10, 16))):
                t0 = _ts(rng, 1)[0]
                amt = int(rng.integers(8, 40)) * 100
                for i in range(4):
                    a = amt * (.97 ** (2 * i))
                    add(t0 + pd.Timedelta(hours=3 * i), us[i], sh[i], a, "P2M")
                    add(t0 + pd.Timedelta(hours=3 * i + 1), sh[i], us[(i + 1) % 4], a * .97, "PAYOUT")

        # C) small-value farming in bursts at a high-reward merchant
        for u in take(12):
            label[u] = ("tiny_payments", 1)
            m = str(rng.choice(high_all))
            for _ in range(int(rng.integers(6, 10))):
                t0 = _ts(rng, 1)[0]
                for _ in range(int(rng.integers(8, 16))):
                    add(t0 + pd.Timedelta(minutes=float(rng.uniform(0, 50))), u, m, rng.integers(20, 80), "P2M")

        # D) multi-account operator: mule accounts earn rewards, then sweep funds to one hub
        for _ in range(3):
            hub, mules = take(1)[0], take(6)
            ms = [str(x) for x in rng.choice(high_all, 2, replace=False)]
            label[hub] = ("many_accounts_one_boss", 1)
            for u in mules:
                label[u] = ("many_accounts_one_boss", 1)
                for t in _ts(rng, int(rng.integers(15, 25))):
                    add(t, u, str(rng.choice(ms)), rng.integers(200, 900), "P2M")
                for t in _ts(rng, int(rng.integers(4, 7))):
                    add(t, u, hub, rng.integers(300, 1500), "P2P")


    tx = pd.DataFrame(rows, columns=["ts", "src", "dst", "amount", "kind", "reward"])
    tx = tx.sort_values("ts").reset_index(drop=True)
    tx.insert(0, "txn_id", [f"T{i:06d}" for i in range(len(tx))])

    accounts = pd.DataFrame({"account": users})
    accounts["scenario"] = accounts.account.map(lambda u: label.get(u, ("normal", 0))[0])
    accounts["is_abusive"] = accounts.account.map(lambda u: label.get(u, ("normal", 0))[1])
    mdf = pd.DataFrame({"merchant": merchants, "reward_rate": [rate[m] for m in merchants]})
    mdf["colluding"] = mdf.merchant.map(lambda m: colluding.get(m, ""))
    return tx, accounts, mdf
