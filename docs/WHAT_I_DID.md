# What I did — project walkthrough

This document is the "how and why" behind everything in this repository. Read it with the report
(`XY_Retail_Project_Report_Anik_Das.pdf`) open: the report is the polished argument, this is the
working log.

## 1. The opportunity and how I chose the problem

- The BITS Pilani Digital Placement Support Cell shared an opportunity with **XY Retail**
  (luxury/fashion retail, HQ New York, R&D centre in Mangalore) through a brochure,
  *The mathematics of luxury retail*. It describes the Data Sciences Group and six open problems.
- The application form asked for a **Project Report (PDF)** and a paragraph describing a model I
  have built (assumptions + validation). No separate question paper was given.
- I chose to solve **Problem 03 (seeing demand behind a sell-out)** and **Problem 04 (when to mark
  down, and how deep)** together, because the two need each other and they map onto my trimester:
  - *Analytics for Retail Management* → markdown calendars, sell-through, margin;
  - *Optimization Methods for Analytics* → backward induction for a finite-horizon MDP;
  - *Analytics of E-Commerce* → price elasticity from randomised price tests;
  - *Deep Learning* → a neural demand-model benchmark.

## 2. The problem in one paragraph

A style arrives for a 12-week season with a fixed buy `Q` at unit cost `c`. Each week the planner
chooses a price multiplier `m_t` (non-increasing, grid 1.0 → 0.5). Demand is random and price
sensitive; sales are `min(demand, stock)`; leftovers are worth (almost) nothing. The goal is to
maximise expected gross margin. Two things make it hard: **recorded sales are not demand** (they stop
at stock-out) and **markdown timing is not random** (planners cut price for styles that are behind
plan). A naive regression gets the wrong elasticity; a fixed markdown calendar wastes the
information in stock.

## 3. What I built

```
simulate.py ──► data (600 train + 300 test styles, 12 weeks)
                   │
                   ├─► estimation.py  pooled Poisson / FE Poisson / naive NB / censored NB + EM + profile CIs
                   │        │  (pilot styles = randomised calendars → exogenous prices)
                   │        ▼
                   │   α̂_s for held-out styles, β̂ = −2.19, k̂ = 3.35
                   │        │
                   ├─► dp_policy.py   Bellman backward induction → policy table per style
                   │        │
                   │        ▼
                   │   run_experiments.py → held-out test: 10 policies × 300 styles × 20 seasons (CRN)
                   │                      + robustness: elasticity, salvage
                   ├─► mc_bias.py     8 independent datasets → bias/RMSE of estimators
                   ├─► dl_benchmark.py neural demand model (embeddings, censored loss, early stopping)
                   ├─► make_figures.py Figures 1–11 + derived statistics
                   └─► build_report.py ReportLab → 23-page PDF
```

### 3.1 The calibrated simulator (`src/simulate.py`)

Because client data are confidential, I built a simulator that reproduces the brief's stylised facts
and has a **known ground truth** so estimators and policies can be audited:

| Component | Value |
|---|---|
| Panel | 600 training styles (362 pilot, 238 reactive) + 300 held-out test styles; 12 weeks; price ladder 1.0…0.5 |
| Demand | `D_st ~ NB(mean λ_st, size k)`, `ln λ_st = α_s + γ_t + β ln m_st`, **β = −2.20**, **k = 2.5** |
| Seasonality | launch and end-of-season peaks, mid-season trough (γ = 0.26, 0.11, 0.01, −0.04, −0.09, −0.14, −0.16, −0.14, −0.06, 0.02, 0.10, 0.18) |
| Buy / cover | Q log-normal(median 40); full-price cover = expected full-price demand ÷ Q, median 0.65 → most styles over-stocked |
| Economics | unit cost 28% of list, salvage 0% in the base case; list price median ₹25,000 |
| Pilot styles (60%) | price calendar drawn at season start from 7 pre-set calendars, applied regardless of sales |
| Reactive styles (40%) | planner heuristic: mark down 10–20 pp when cumulative sales lag a forecast-based target; price for week t+1 set after week t sales |

Resulting data: **19.3%** of in-stock style-weeks record zero sales; **5.1%** of in-stock weeks end in a
stock-out, rising to **26.5%** at 50% off and falling to **1.6%** at full price.

### 3.2 The demand model and EM (`src/estimation.py`)

- **Model:** NB2 with style intercepts α_s, week effects γ_t and pooled elasticity β. NB2 was chosen
  for counts, over-dispersion (`Var = λ + λ²/k`) and natural zeros.
- **Censoring:** recorded sales `S_st = min(D_st, I_st)`. If a week starts with stock and ends at zero,
  all we know is `D_st ≥ S_st`. The observed likelihood uses the pmf for uncensored weeks and the
  survival probability for censored weeks.
- **EM:** E-step = expectation of `D` under the truncated NB (`E[D | D ≥ s]`) plus truncated weights
  for the dispersion update; M-step = expected complete-data NB log-likelihood with analytic
  gradients (L-BFGS-B). The score is `(d − λ)/(1 + λ/k)`; for k it uses digamma functions.
- **Inference:** 95% profile-likelihood intervals via grid + bisection on the likelihood-ratio
  statistic (3.84).
- **Identification:** on reactive styles, markdowns follow weak past sales, so within-style
  comparisons suffer a mean-reversion bias (the "Ashenfelter dip" logic). Pilot styles' calendars are
  randomised → exogenous price variation conditional on style and week.

| Estimator | Data | β̂ | 95% CI | k̂ |
|---|---|---|---|---|
| Pooled Poisson (no FE) | all | −1.67 | — | — |
| Poisson FE | all | −2.63 | — | — |
| NB FE naive | all | −2.81 | — | 3.03 |
| NB FE naive | reactive only | −6.43 | — | 3.55 |
| Poisson FE | pilot only | −1.81 | — | — |
| NB FE naive | pilot only | −1.88 | [−2.13, −1.62] | 3.19 |
| **NB FE + EM** | **pilot only** | **−2.19** | **[−2.46, −1.93]** | **3.35** |
| Truth | | −2.20 | | 2.50 |

Demand recovery: on the 203 censored pilot style-weeks, recorded sales average 6.1 units, true latent
demand 11.7, EM posterior mean 12.7. Season totals: recorded 13,164 vs true 14,290 (−8.6%);
EM-recovered 14,493 (+1.4% vs truth).

Monte Carlo across 8 independent datasets (`outputs/mc_bias_summary.json`): pooled Poisson bias +0.74,
FE NB all-history bias −0.58, pilot naive NB bias +0.18, **EM bias −0.08**, RMSE 0.27 → 0.25.
The dispersion k̂ is biased upward (mean 3.25 vs 2.50) — known incidental-parameters effect in short
fixed-effect panels; noted as a limitation.

### 3.3 The markdown dynamic program (`src/dp_policy.py`)

- State `(t, i, j)` = week, remaining stock, last price index; action = price index `a ≥ j`
  (prices can only fall); demand NB with mean `exp(α_s + γ_t + β ln m_a)`; reward
  `(P0 m_a − c) · E[min(D, i)]`; terminal value `s · i`.
- Solved **exactly by backward induction**; transition probabilities come straight from the NB pmf.
  One style solves in milliseconds; 300 test styles in a couple of seconds.
- Evaluation: 300 held-out styles × 20 fresh "Season B" seasons per policy, **common random numbers**
  (same uniforms mapped through the inverse NB CDF) so policy differences are paired and low-variance.

**Held-out results (mean gross margin per style, ₹ thousands):**

| Policy | Margin | Lift vs tuned | Sell-through | Regret vs oracle |
|---|---:|---:|---:|---:|
| Myopic (maximise this week's margin) | 275 | −46.5% | 98.7% | 50.0% |
| Fixed 30% at week 6 | 490 | −4.5% | 81.5% | 10.7% |
| Fixed 20% at week 4 | 495 | −3.6% | 77.2% | 9.9% |
| Historical reactive heuristic | 492 | −4.2% | 76.6% | 10.4% |
| No markdown | 511 | −0.5% | 63.5% | 7.0% |
| Tuned fixed calendar (best of 70) | 513 | — | 68.0% | 6.5% |
| Cover rule | 523 | +1.9% | 94.5% | 4.7% |
| DP — naive elasticity (−1.88) | 543 | +5.9% | 86.3% | 1.0% |
| **DP — EM (−2.19)** | **542** | **+5.7%** (95% CI +4.8%…+6.5%) | **88.6%** | **1.2%** |
| DP — oracle | 549 | +7.0% | 89.2% | 0% |

Per-style lift of DP-EM vs the tuned calendar: **92.3%** of styles improve; median +4.2% (+₹21.7k);
10th–90th percentile +0.5% to +26.2%.

Honest nuance: DP-naive is ₹1.2k (0.2%) *better* than DP-EM in the base test — the DP is flat near
the optimum. The censoring correction matters more for the estimate itself and for demand recovery;
the report says so explicitly.

**Robustness.**
- Elasticity misspecification: if truth is −2.25, DP-EM regret is 1.3% (tuned calendar 6.9%);
  if truth is −1.35, DP-EM over-discounts and finishes 3.3% below the oracle (and below no
  markdown). Main risk = elasticity uncertainty → recommend a randomised price ladder / holdout.
- Salvage value: at 10% DP-EM beats no markdown by 2.0%; at 25% the DP marks down only 44% of styles
  (avg max discount 22%) and matches the oracle.

### 3.4 Deep-learning benchmark (`src/dl_benchmark.py`)

- Model: 4-d style embedding + ln m + 12-week one-hot → two hidden layers (16, 8; ReLU) → log mean;
  learnable dispersion; trained on the same censored pilot history with the **censored NB loss**
  (pyTorch, CPU).
- Fairness: validation split of 61 styles (every sixth), early stopping, weight decay 1e-2; for unseen
  test styles all weights frozen and a 4-d embedding is fitted per style to its own Season A history.
- Scored on held-out Season B latent demand (300 styles × 12 weeks × 20 draws = 72,000 points).

| Model | Params | Held-out log-lik | Rel. bias | MAE | k̂ | Implied β |
|---|---:|---:|---:|---:|---:|---:|
| NB — EM (censored) | 376 | −2.315 | +5.8% | 1.13 | 3.35 | −2.19 |
| NB — naive | 376 | −2.308 | −1.0% | 0.97 | 3.19 | −1.88 |
| Neural net (early-stopped) | 3,082 | −2.312 | +6.5% | 1.08 | 1.33 | −2.10 |
| Oracle | — | −2.237 | 0% | 0 | 2.50 | −2.20 |

The network ties the structured model but does not beat it, and without early stopping / weight decay
an earlier configuration scored **−4.28** (bad overfit). Verdict: structured model primary, network as a
challenger (and useful when styles carry rich attributes/images and histories are longer).

## 4. Bugs and dead ends along the way (the useful part)

These cost real time and are worth remembering:

1. **First simulator was unrealistic for the decision.** With salvage at 10% of list price, markdowns
   were almost never optimal (the DP just matched "no markdown"); the best fixed schedule was also
   "no markdown". I recalibrated: salvage 0, unit cost 28%, median cover 0.65, β −2.2, k 2.5 → the DP
   now adds ~6–7% and heuristics clearly lose.
2. **Mix of regimes changed the bias story.** With only reactive histories, FE estimates were
   strongly biased (−6.43) because markdowns follow weak past sales. Adding a 60% randomised "pilot"
   regime isolates the censoring bias (+0.18) and makes EM's correction visible.
3. **EM likelihood was not monotone.** Two bugs:
   - the gradient with respect to `log k` was missing its factor `k` (caught by a finite-difference
     gradient check: max error fell from 28 to 9×10⁻⁸);
   - `nb_logsf` batched rows by tail cutoff and accidentally included `d < s` terms for rows with a
     larger `s`; the censored survival probability was wrong for some rows (caught because EM
     decreased the likelihood). Fixed by masking `d ≥ s`. After that: monotone likelihood, EM matches
     direct MLE on a test panel to 5 decimals.
4. **Recentring γ before EM init.** The EM parameterisation drops γ₁ (corner constraint). Passing a
   recentred γ (γ₁ ≠ 0) while keeping α as-is starts from a different model; I now keep raw
   (corner-constrained) parameters for EM/profile, and recentre only for reporting.
5. **DP monotonicity direction.** Prices can only *fall*, so the action index must satisfy `a ≥ j`
   (the grid is descending). I first coded `a ≤ j` → the DP could never mark down and equalled "no
   markdown". Caught by checking DP value against a fixed 20%-off schedule; fixed with a suffix argmax.
   Also set action = current price when stock is 0 (ties had picked 50% discounts).
6. **DL overfit.** Wider network, 8-d embeddings, 1,500 epochs, no early stopping → held-out −4.28.
   Added validation split + early stopping (epoch 80) + weight decay + smaller embeddings → −2.312.
7. **Report rendering.** Matplotlib mathtext lacks `\Big`, `\ge`, `\Pr` → auto-replacements in the
   equation renderer; duplicate "Table 1. Table 1." captions from a helper → fixed; long equations
   were rendered too small when scaled to full width → shortened/split; TOC spilled to a second page
   → H1-only TOC with compressed leading; forced page breaks left half-empty pages → replaced by
   flow + conditional breaks; combining tilde `d̃` rendered as `ð` in the PDF → renamed to `e_st`.

## 5. Repository map and how to rerun

See the root `README.md` ("Reproduce everything"). In short: `pip install -r requirements.txt`, then
run `run_experiments.py`, `mc_bias.py`, `dl_benchmark.py`, `make_figures.py`, `build_report.py` in that
order (~6 min total). Key files to read first:

- `src/estimation.py` → `em_censored_nb`, `profile_beta`, `profile_beta_naive`
- `src/dp_policy.py` → `solve_dp`, `run_policy`
- `outputs/results.json` → single source of every number in the report
- `outputs/verification_report.txt` → automated checks on the report, numbers, zip and code
- `docs/STUDY_NOTES.md` → one-page recap for interviews

## 6. What I would do next (with real data, or as extensions)

1. **Real anonymised XY Retail data:** run the diagnostics of report Table 12 (zero share, censoring
   by price, price variation within style after week effects, pilot/calendar availability). If there
   is no exogenous price variation, run a small pilot (5–10% of styles with pre-set calendars) or use
   an instrument; report the EM elasticity next to the naive number so the client sees the size of
   the correction.
2. **Hierarchical / Bayesian NB model** (random slopes for β, random intercepts for α_s) to reduce
   the short-panel dispersion bias and to pass parameter uncertainty into the DP (robust/Posterior
   DP instead of plug-in).
3. **Channel split** (boutique vs e-commerce): separate elasticities, sold-out flags online, returns
   and shipping costs; jointly with stock allocation across channels (Problem 05).
4. **Style attributes for new styles** (images, colour, category, price tier) — analogue forecasting
   / hierarchical Bayes (Problem 01) and zero-inflated / Croston methods for intermittent sizes
   (Problem 02).
5. **Causal check of markdown lift** (Problem 06): difference-in-differences / synthetic control on
   holdout styles to validate the model-implied lift against a real experiment.

## 7. Lessons

- Identification is worth more than model complexity: the choice of *which price variation to use*
  moved the elasticity from −1.67 to −6.43; a good censoring correction moved it by ~0.3.
- "No effect" is a finding: the DP being flat near the optimum (naive vs EM 0.2% apart) is as useful
  to report as the 5.7% headline, and it shaped the robustness section.
- Honest disclosure of simulated data and limitations (k̂ bias, pooled β, plug-in DP) makes the work
  more credible, not less.
- Baseline tuning matters: "best of 70 fixed calendars tuned on training styles" is a much fairer
  benchmark than a strawman rule.
