# Study notes — "Clearing the Season" (XY Retail project report)

One page to read before any conversation with the XY Retail team, or to refresh the whole project in ten minutes. Everything here is in the report (section refs in brackets).

## The 30-second pitch

Luxury styles arrive with a fixed buy and are marked down over a 12-week season. I built two coupled models: (1) a demand model that recovers true demand and price elasticity from sales that are censored when stock runs out (**Problem 03**), and (2) a finite-horizon dynamic program that turns those estimates into a weekly markdown path (**Problem 04**). Because client data are confidential, everything is tested on a calibrated simulator with known ground truth — and the code drops onto real data unchanged. On 300 held-out styles × 20 simulated seasons the EM-calibrated policy earns **+5.7% gross margin** over the best of 70 fixed markdown calendars, improves **92% of styles**, and trails an oracle that knows the true parameters by only **1.2%**. [§3–5]

## The three numbers to remember

| Number | What it means |
|---|---|
| **−2.19** (95% CI [−2.46, −1.93]) | Elasticity recovered by the censored NB + EM estimator on randomised pilot styles; true value −2.20. Naive shortcuts gave −1.67 (pooled), −1.88 (pilot, ignoring censoring), −2.81 (all history, reactive timing), −6.43 (reactive only). [Table 5, Fig 3] |
| **+5.7%** (95% CI +4.8% to +6.5%) | Gross-margin lift of DP-EM over the tuned fixed calendar (₹542k vs ₹513k per style), with 88.6% sell-through vs 68%. [Table 8, Fig 7] |
| **3.3%** | Regret vs oracle when the true elasticity is −1.35 instead of −2.20 — the DP over-discounts and even falls below no markdown. Elasticity uncertainty is the main risk. [Table 9, Fig 9A] |

## The model in four bullets

1. **Demand:** `D_st ~ NegBin(mean λ_st, size k)`, `ln λ_st = α_s + γ_t + β ln m_st`. Style fixed effects absorb style appeal; week effects absorb seasonality; β is pooled because each style has only 12 weeks. [§3.1]
2. **Censoring:** recorded sales are `min(D, stock)`. A week that starts with stock and ends at zero only tells us `D ≥ sales`. I maximise the observed likelihood (pmf for uncensored weeks, survival probability for censored weeks) with **EM**: E-step = truncated Negative Binomial mean; M-step = weighted NB likelihood with analytic gradients. 12 iterations, likelihood rises monotonically. [§3.2–3.3, Fig 4]
3. **Identification:** reactive markdowns are triggered by weak past sales, so within-style estimates are biased (mean reversion → −2.81 or −6.43). 60% of styles have **randomised pre-committed calendars**, which gives exogenous price variation. [§3.4]
4. **Decision:** state = (week, stock, last price); action = price ≤ last price from {1.0, …, 0.5}; Bellman recursion solved exactly by backward induction (milliseconds per style). Policy maps show: cut in proportion to excess stock, hold when stock is scarce, deepen near the end. [§4, Fig 6]

## Questions you are likely to get — and short answers

**"Why not just regress log sales on log price?"** Zeros break logs, and two biases bite: pooled regressions compare weak discounted styles with strong full-price ones (−1.67); style+week fixed effects on reactive history are biased the other way (−2.81) because price responds to past shocks. Censoring also flattens the demand curve at low prices. Each correction is in Table 5.

**"Why does censoring matter if DP-naive does as well as DP-EM?"** Honest answer from the report: in the base case the two policies are within 0.2% of each other because the DP is flat near the optimum. Censoring matters for the *estimate* (the naive CI [−2.13, −1.62] excludes the true −2.20; the EM CI contains it), for demand recovery (recorded sales understate total demand by 8.6%; EM brings it within 1.4%), and for policy under heavier markdowns. [§5.1, Fig 5]

**"Why does the DP beat fixed rules so clearly?"** Fixed calendars discount fast-selling styles that did not need it — the best of 70 fixed calendars beats no markdown by only 0.5%, and fixed 30%-at-week-6 loses 4.5%. The historical reactive heuristic loses 4.2%, the myopic rule loses 46%. Only policies conditional on stock (DP, or the simpler cover rule at +1.9%) create value. [Table 8]

**"What about a neural network?"** We trained one fairly: 4-d style embeddings + log price + week one-hot → MLP → log mean, censored NB loss, weight decay, early stopping on 61 validation styles. It ties the structured model on held-out log-likelihood (−2.31 vs −2.32) and implies elasticity −2.10 — but with 3,082 parameters vs 376, a wrong dispersion (1.33 vs 2.5), and it overfits badly without early stopping (an unregularised variant scored −4.28). ML used with judgement: structured model primary, network as challenger. [§5.3, Table 11]

**"What would you do first on our real data?"** Run the diagnostics in Table 12 (zero share, censoring rate by price, price variation within style after week effects); check whether a pilot or other exogenous price variation exists; fit Section 3 and report the elasticity next to the naive number; shadow-run the DP on one over-stocked sub-collection for six weeks with a randomised holdout. [§6.1–6.2]

**"What are the limitations?"** Simulated data (magnitudes illustrative, mechanisms transferable); pooled elasticity (no style-specific slopes yet); single style-location (no substitution/competition); prices assumed predetermined; k̂ biased up in short panels (3.25 vs 2.5); plug-in DP ignores parameter uncertainty; salvage 0 in the base case. [§6.4]

## If they probe the maths

- NB2 variance: `λ + λ²/k`; score w.r.t. `η = ln λ`: `(y − λ)/(1 + λ/k)`. [Appendix B.1]
- Censored score: `∂/∂η ln P(D ≥ y) = −(E[D | D ≥ y] − λ)/(1 + λ/k)` — the EM imputation plugs into the same score. [B.2]
- Profile-likelihood CI: `{β : 2[ℓ(β̂) − ℓ(β)] ≤ 3.84}`. [B.4]
- DP transition: from stock `i`, `P(i' = i − d) = f(d)` for `1 ≤ d ≤ i`, `P(i' = 0) = P(D ≥ i)`; terminal value `s·i`. [B.3]

## Things to be honest about

- The data are simulated to the brief's stylised facts; say so immediately and explain why (client data confidentiality, known ground truth for auditing, drop-in code).
- The EM dispersion estimate is biased upward and the naive DP is marginally better in the base test — both are stated in the report; they show where the remaining work is (hierarchical/Bayesian model, robust DP over a posterior of β).
- Be ready to derive the EM E-step and the Bellman equation on a whiteboard.
