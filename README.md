# Clearing the Season

### Recovering hidden demand and optimising markdowns in luxury retail

**XY Retail Data Sciences Group — Open Problems 03 & 04** · Project report and reproducible analysis

**Anik Das** — M.Sc. Data Science & AI, BITS Pilani Digital · Roll No. 2025EM1100026 · Cohort 1

---

## At a glance

Luxury fashion houses commit to a seasonal buy months before demand is seen, then decide week by week whether to hold price or mark down — and by how deep. This repository contains the two coupled models that decision needs, the code that runs them, and the full project report:

| | |
|---|---|
| **Problem 03 — Seeing demand behind a sell-out** | A Negative Binomial demand model with style and week fixed effects, fitted by an **EM algorithm** to sales that stop at stock. On randomised "pilot" styles it recovers elasticity **−2.19** (95% profile CI [−2.46, −1.93]) against a true **−2.20**, where naive methods give −1.67 to −6.43. |
| **Problem 04 — When to mark down, and how deep** | An exact **finite-horizon dynamic program** over (week, stock, last price). On 300 held-out styles × 20 simulated seasons it earns **+5.7% gross margin** over the best of 70 fixed markdown calendars, with **88.6% sell-through**, improving **92.3% of styles**, and trailing an oracle DP by only **1.2%**. |
| **Full report** | [`XY_Retail_Project_Report_Anik_Das.pdf`](XY_Retail_Project_Report_Anik_Das.pdf) — 23 pages, 11 figures, 13 tables |
| **Study notes** | [`docs/STUDY_NOTES.md`](docs/STUDY_NOTES.md) — one-page recap of the model, numbers and likely questions |
| **Walkthrough** | [`docs/WHAT_I_DID.md`](docs/WHAT_I_DID.md) — how the project was built, decisions, bugs fixed, lessons |

> **Data disclosure.** XY Retail's client data are confidential and available only to selected interns. Everything here therefore runs on a **calibrated simulator** (`src/simulate.py`) built to the brief's stylised facts — sparse counts, short histories, deep-discount stock-outs and reactive markdown timing — with a known ground truth so every estimator and policy can be audited. It is a test bed for the modelling pipeline, not evidence about any client's demand. With real anonymised data, the estimation and optimisation code is unchanged; only the data-loading step in `docs/WHAT_I_DID.md` / report §6.1 changes.

---

## Headline results

**Estimation — seven ways to estimate the same elasticity (true β = −2.20, k = 2.5)**

| Estimator | Data used | β̂ | 95% CI | k̂ | What drives the number |
|---|---|---|---|---|---|
| Pooled Poisson, no fixed effects | all 600 styles | −1.67 | — | — | weak styles get discounted: selection bias toward zero |
| Poisson, style + week FE | all 600 styles | −2.63 | — | — | reactive timing pushes the estimate too negative |
| NB, style + week FE (naive) | all 600 styles | −2.81 | — | 3.03 | timing + censoring |
| NB, style + week FE (naive) | reactive styles only | −6.43 | — | 3.55 | endogenous timing dominates |
| Poisson, style + week FE | pilot styles only | −1.81 | — | — | exogenous prices, still ignores censoring |
| NB, style + week FE (naive) | pilot styles only | −1.88 | [−2.13, −1.62] | 3.19 | censoring attenuates toward zero |
| **NB, style + week FE, EM (censored)** | **pilot styles only** | **−2.19** | **[−2.46, −1.93]** | **3.35** | **exogenous prices + censored likelihood** |

Across the 203 censored pilot style-weeks, recorded sales average 6.1 units while true latent demand averages 11.7; the EM imputation recovers 12.7. Across all pilot style-weeks, recorded sales understate total demand by **8.6%**; the EM-recovered total is within **1.4%** of the truth.

![Elasticity estimates against the true value](figures/fig03_elasticity_estimates.png)

**Decision — held-out test, 300 styles × 20 simulated seasons (common random numbers)**

| Policy | Margin (₹k / style) | Lift vs tuned calendar | Sell-through | Avg price (% full) | Win rate vs tuned | Regret vs oracle |
|---|---|---:|---:|---:|---:|---:|
| No markdown | 511 | −0.5% | 63.5% | 100% | 30% | 7.0% |
| Tuned fixed calendar (best of 70) | 513 | — | 68.0% | 95.2% | — | 6.5% |
| Historical reactive heuristic | 492 | −4.2% | 76.6% | 86.5% | 45% | 10.4% |
| Fixed 30% at week 6 | 490 | −4.5% | 81.5% | 81.4% | 50% | 10.7% |
| Cover rule (stock-aware heuristic) | 523 | +1.9% | 94.5% | 76.8% | 72% | 4.7% |
| DP — naive elasticity | 543 | +5.9% | 86.3% | 83.0% | 95% | 1.0% |
| **DP — EM (proposed)** | **542** | **+5.7%** | **88.6%** | **81.8%** | **92%** | **1.2%** |
| DP — oracle (true parameters) | 549 | +7.0% | 89.2% | 81.8% | 99% | 0% |

![Policy comparison](figures/fig07_policy_comparison.png)

**Decision logic — the optimal markdown map** (over-stocked held-out style, Q = 50, full-price cover 0.41): discount depth is a function of excess stock relative to expected remaining sales; hold price when stock is scarce; deepen as the season closes.

![Optimal markdown map](figures/fig06_dp_policy_maps.png)

**Robustness — elasticity uncertainty is the main risk**

| True elasticity in test season | No markdown | Tuned fixed | DP — naive | DP — EM | Oracle margin (₹k) |
|---|---:|---:|---:|---:|---:|
| −2.25 (more elastic) | 7.5% regret | 6.9% | 1.1% | **1.3%** | 552 |
| −1.80 | 2.7% | 3.3% | 0.7% | **1.0%** | 525 |
| −1.35 (much less elastic) | 0.0% | 1.9% | 2.7% | **3.3%** | 511 |

At a true elasticity of −1.35 the DP over-discounts and falls below no markdown — validate elasticity with a randomised price ladder / holdout before scaling markdown depth. Higher salvage value rationally switches markdowns off: at 25% of list price the DP discounts only 44% of styles and matches the oracle.

**Deep-learning benchmark — ML used with judgement**

A small neural demand model (4-d style embeddings + log price + week one-hot → MLP, censored NB loss, weight decay and early stopping) ties the structured model on held-out Season B latent-demand log-likelihood (**−2.312** vs **−2.315**; oracle −2.237) and implies an elasticity of **−2.10** — but uses 3,082 parameters vs 376, mis-estimates dispersion (1.33 vs 2.5), and overfits badly without early stopping (an unregularised variant scored −4.28). The structured model stays primary; the network is a challenger.

![Deep-learning benchmark](figures/fig10_dl_benchmark.png)

---

## Repository layout

```
.
├── XY_Retail_Project_Report_Anik_Das.pdf   # the full project report (23 pages)
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── simulate.py         data-generating process (600 train + 300 test styles, 12-week season)
│   ├── estimation.py       Poisson / NB fixed-effect estimators, censored NB likelihood, EM, profile CIs
│   ├── dp_policy.py        finite-horizon DP solver + vectorised policy simulation (common random numbers)
│   ├── run_experiments.py  end-to-end runner: estimators, CIs, 70-calendar tuning, 10 policies, robustness
│   ├── mc_bias.py          estimation repeated on 8 independent simulated datasets
│   ├── dl_benchmark.py     PyTorch neural demand model with style embeddings and early stopping (CPU)
│   ├── make_figures.py     Figures 1–11 + derived statistics
│   ├── report_lib.py       ReportLab layout library (styles, tables, equations, cover)
│   └── build_report.py     assembles the PDF report from results.json / CSVs
├── outputs/                results.json, policy_*.csv, robustness_*.csv, mc_bias*, dl_*, em_history.csv,
│                           profile_*.csv, demand_recovery.json, verification_report.txt, run logs
├── figures/                fig01–fig11 PNGs + cover_chart.png  (figures/eq rendered on demand)
└── docs/
    ├── WHAT_I_DID.md       walkthrough: decisions, bugs fixed, results, lessons
    └── STUDY_NOTES.md      one-page revision sheet / interview prep
```

`cache/` (fitted objects, created by `run_experiments.py`) and `figures/eq/` (rendered equations) are generated and git-ignored.

## Reproduce everything

Tested with Python 3.14 on Windows; ≈6 minutes total on a laptop CPU.

```bash
pip install -r requirements.txt

python src/run_experiments.py   # data, estimation, profile CIs, policy evaluation, robustness  (~4.5 min)
python src/mc_bias.py           # 8-dataset Monte Carlo bias study                           (~1 min)
python src/dl_benchmark.py      # neural demand-model benchmark                              (~10 s)
python src/make_figures.py      # Figures 1–11 + demand_recovery.json / figure_stats.json    (~10 s)
python src/build_report.py      # rebuilds XY_Retail_Project_Report_Anik_Das.pdf             (~15 s)
```

All random draws are seeded (dataset seed `20261230`; evaluation, tuning and heuristic streams are fixed offsets of the same generator), so every number quoted above and in the report reproduces exactly.

## Method in brief

**Demand.** For style *s*, week *t*, price multiplier *m*:

$$D_{st}\sim \mathrm{NB}(\lambda_{st},k),\qquad \ln\lambda_{st}=\alpha_s+\gamma_t+\beta\ln m_{st},\qquad \mathrm{Var}(D_{st})=\lambda_{st}+\lambda_{st}^2/k$$

Style intercepts absorb style appeal, week effects absorb seasonality, and β is pooled. Recorded sales are $S_{st}=\min(D_{st}, I_{st})$; a week starting with stock and ending at zero is right-censored ($D_{st}\ge S_{st}$).

**Censored likelihood and EM.** Uncensored weeks contribute $\log f(y_{st}\mid\lambda_{st},k)$; censored weeks contribute $\log\Pr(D_{st}\ge y_{st}\mid\lambda_{st},k)$. The E-step computes the truncated Negative Binomial mean $\tilde d_{st}=\mathbb{E}[D_{st}\mid D_{st}\ge y_{st}]$ (and the truncated weights for $k$); the M-step maximises the expected complete-data NB likelihood with analytic gradients via L-BFGS-B. In this data EM converges in 12 iterations with a monotone likelihood; 95% confidence intervals come from the profile likelihood.

**Identification.** Reactive markdowns respond to past weak sales, which biases within-style estimates (mean reversion → −2.81 or −6.43). 60% of simulated styles follow **randomised pre-committed markdown calendars**, giving exogenous price variation; the censored likelihood then removes the remaining bias.

**Markdown policy.** State $(t, i, j)$ = week, units remaining, last price index (prices can only fall: actions $a\ge j$ from {1.0, …, 0.5}). Bellman recursion solved exactly by backward induction, with terminal value $V_{T+1}(i,j)=s\,i$:

$$V_t(i,j)=\max_{a\ge j}\Big\{(P_0 m_a-c)\,\mathbb{E}[\min(D_t(m_a),i)]+\sum_{i'=0}^{i}\Pr(i'\mid t,i,a)\,V_{t+1}(i',a)\Big\}$$

**Verification.** Analytic gradients checked against finite differences (max abs error 9×10⁻⁸); EM matches direct maximisation of the observed log-likelihood on a test panel; the DP value was validated against Monte Carlo and against fixed schedules on identical draws. See `outputs/verification_report.txt`.

## License & disclaimer

Code is released under the [MIT License](LICENSE). The report text and figures are © 2026 Anik Das. The XY Retail name and the original project brief belong to XY Retail India Private Limited; this is an independent student project and is not affiliated with or endorsed by XY Retail.
