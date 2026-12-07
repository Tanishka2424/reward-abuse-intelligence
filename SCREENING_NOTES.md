# Sarvatra screening notes (Reward Abuse Intelligence)

## 1. What public sources say (checked 7 Dec 2026)
- Sarvatra Rewards launched 2024, built with Single.id (Enigmatic Smile). Customers of participating banks earn
  reward points ("v-rupees", 1-12%) when they PAY AFFILIATED MERCHANTS by UPI or RuPay debit card.
  Points are pooled across merchants and redeemed for discounts. Source pages: sarvatra.tech/services/sarvatra-rewards,
  sarvatra.tech/company-overview, Single.id press release (Feb 2024).
- Single.id's stated role: consolidated user identity across reward programmes and avoiding "double dipping".
  That is identity/attribution control. It is not behavioural abuse detection.
- Fraud monitoring in UPI is mostly owned by banks/PSPs: NPCI provides an FRM tool for rules/alert/decline, and vendors
  (FSS Sentinel, Wibmo Trident, Protectt etc.) score payments for theft-style fraud (account takeover, device, location).
- I found NO public Sarvatra product for reward-abuse detection. That is absence of evidence, not proof. Ask, don't assert.

## 2. IMPORTANT: adjust the framing in your synopsis
Your synopsis talks about repeated A<->B transfers and A->B->C->A circular transfers. If rewards are earned only on
merchant payments, plain P2P loops earn nothing. The prototype therefore models abuse where a REWARDED MERCHANT LEG exists:
round-tripping with a colluding merchant, circular flow through shell merchants, burst small-value farming,
multi-account operators sweeping to a hub. P2P-only loops (friends splitting bills) are treated as weak signal.
Your synopsis lists merchant-side collusion as future scope. Say it is the core case and that the prototype covers it.
Verify this reading with the screener ("my understanding is rewards accrue on merchant payments, is that right?").

## 3. Positioning (one sentence)
"Existing controls check who you are and whether a payment is stolen; this checks whether the activity is genuine
reward-earning behaviour, as a review-queue layer for human analysts."

## 4. Demo script (5 min). Run `streamlit run app.py` BEFORE the session; keep a screen recording as backup.
Warm-up: open the app, go to the Live demo tab and click each of the 4 attacks once (first run of each takes a second or two), then press Reset.
1. Live demo tab (30s): "This is a clean month of simulated traffic. Zero accounts in Review." Say "simulated" out loud.
2. Pick 'Pay and get refunded' and press Inject attack (1.5 min): show the before/after metrics, the table (risk before vs after),
   open one attacker, read the reasons, show the money-flow graph.
3. Reset, inject 'Money going in circles' (1 min): rules do NOT catch it, graph does. This is why three layers.
4. Stress test (1 min): press 'Run stress test' for the circle attack, show where the red bars shrink, say it is a real limit.
5. Overview / Merchants tabs (1 min): the by-scenario table and merchants with high return ratios. Read the evaluation warning yourself.
6. Close with the limits (30s).

## 4b. Stress test results (seed 7; each attack at 0 / 25 / 50 / 75 / 100% "hiding")
Review-tier catches, with M = only Monitor and miss = not flagged. 0 innocent accounts reached Review in any run.
- Pay and get refunded: 6/6 caught up to 50%, then 0 Review, 6 Monitor at 75-100% (merchant returns <~46% of the money, so the round-trip rule stops firing).
- Money going in circles: 4/4 at 0%, then 0 Review from 25% (money leaks ~12% per hop, so the loop no longer looks like circulation). 1 of 4 missed entirely at 75-100%.
- Tiny payments again and again: 3/3 caught up to 75%, 0 Review at 100% (bursts shrink to ~2 payments, so velocity rules stop firing).
- Many accounts, one boss: 7/7 up to 50%, then 0 Review at 75%+ with 5 of 7 missed (accounts send money to the hub fewer than 3 times, below the graph's repeat filter).
Say: "Where it breaks is where my fixed thresholds sit. The circle attack breaks first. Next steps would be adaptive thresholds and weaker-evidence combination."

## 4c. Money at risk
Review queue can be sorted by reward Rs earned. The live tab shows the reward Rs farmed by the injected attack. These are simulated rupees.

## 5. Claims you CAN make
- Built end to end in Python: generator, 5 rules, graph cycle/cluster detection, Isolation Forest, noisy-OR scoring, dashboard, small API.
- Across 7 random seeds the Review tier caught 98-100% of planted abusers with 0 false positives; Monitor+Review caught the same
  with ~17-23 false positives (legit tea-stall repeaters, bill-splitting friends, unusual normals).
## Claims you must NOT make
- That it works on real traffic, or "95% accuracy". The abuse patterns, labels, and thresholds are all mine.
- That XGBoost, PostgreSQL, Docker, or real-time scoring are built. They are not.
- That Sarvatra lacks fraud monitoring.
- That weights are learned. They are hand-set: risk = 1-(1-.7*rules)(1-.8*graph)(1-.5*ml), Monitor>=30, Review>=60.

## 6. Questions to expect
Q: How do you validate without real data?  A: I can't; this only shows the pipeline detects planted patterns and that the
   hard negatives (daily-chai repeaters, friends splitting bills) mostly stay out of Review. Next step: labelled cases / analyst feedback.
Q: Why not supervised?  A: No trustworthy labels. Self-generated labels would make a supervised model's score meaningless. Isolation Forest needs none.
Q: How do you avoid blocking genuine users?  A: Output is a score for human review, not auto-block. Review needs strong evidence from
   rules or graph. ML alone can only reach Monitor (max 50).
Q: Why a graph?  A: Per-account features look normal in rings and multi-account setups. Only the flow structure shows them.
Q: Scalability?  A: Features are batch group-bys; cycle search runs on a pruned graph (edges with >=3 repeats, length <=8). It is a batch design,
   not real-time. For production I would score incrementally and run graph analysis on a schedule.
Q: Does this overlap with your existing controls?  A: Ask them what they have for reward abuse. Don't claim they have nothing.
Q: What would break it?  A: Abusers who stay below thresholds, vary amounts, use many merchants, or rotate accounts. Thresholds are static here.
Q: Why these weights?  A: Hand-set so no single layer is certain; independent layers agreeing compound. Not tuned on real data.
