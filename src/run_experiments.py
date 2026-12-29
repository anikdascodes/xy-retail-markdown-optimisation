"""End-to-end experiment runner for the XY Retail project report.

Run:  python src/run_experiments.py
Outputs: cache/data.pkl, outputs/*.json, outputs/*.csv
"""
from __future__ import annotations

import json, pickle, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import simulate as sim
import estimation as est
import dp_policy as dp
from estimation import observed_loglik, nb_logpmf

OUT = ROOT / "outputs"; CACHE = ROOT / "cache"
OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
SEED = 20261230
R_EVAL = 20
T = 12


def tic(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def recenter(alpha, gamma):
    mg = float(np.mean(gamma))
    return alpha + mg, gamma - mg


def estimate_alpha_censored(df_s, beta, gamma, k):
    x = np.log(df_s["price_mult"].to_numpy(float))
    y = df_s["units_sold"].to_numpy(float)
    cens = df_s["censored"].to_numpy(int)
    t = (df_s["week"].to_numpy() - 1).astype(int)

    def nll(a):
        lam = np.exp(a + gamma[t] + beta * x)
        return -observed_loglik(y, cens, lam, k)

    return float(minimize_scalar(nll, bounds=(-6.0, 8.0), method="bounded",
                                 options=dict(xatol=1e-5)).x)


def estimate_alpha_naive(df_s, beta, gamma, k):
    x = np.log(df_s["price_mult"].to_numpy(float))
    y = df_s["units_sold"].to_numpy(float)
    t = (df_s["week"].to_numpy() - 1).astype(int)

    def nll(a):
        lam = np.exp(a + gamma[t] + beta * x)
        return -float(nb_logpmf(y, lam, k).sum())

    return float(minimize_scalar(nll, bounds=(-6.0, 8.0), method="bounded",
                                 options=dict(xatol=1e-5)).x)


def summarise_by_style(df_style: pd.DataFrame, styles: pd.DataFrame):
    md = df_style["first_markdown_week"].to_numpy()
    return {
        "margin_mean": float(df_style["margin"].mean()),
        "margin_median": float(df_style["margin"].median()),
        "margin_p10": float(df_style["margin"].quantile(0.10)),
        "margin_p90": float(df_style["margin"].quantile(0.90)),
        "sellthrough": float(df_style["sellthrough"].mean()),
        "leftover_mean": float(df_style["leftover"].mean()),
        "avg_price": float(df_style["avg_price"].mean()),
        "stockout_weeks": float(df_style["stockout_weeks"].mean()),
        "max_discount_mean": float(df_style["max_discount"].mean()),
        "share_marked_down": float((df_style["max_discount"] > 1e-9).mean()),
        "first_md_week": float(md[md > 0].mean()) if (md > 0).any() else float("nan"),
        "units_sold": float(df_style["units_sold"].mean()),
    }


def main():
    t_start = time.time()
    # ------------------------------------------------------------------ data
    dgp = sim.DGP()
    tic("Simulating calibrated dataset ...")
    data = sim.build_dataset(seed=SEED, dgp=dgp, pilot_share=0.60)
    tr_A = data["train_A"]; te_A = data["test_A"]
    train_styles = data["train_styles"]; test_styles = data["test_styles"]
    gamma_true = data["gamma"]; k_true = dgp.k_disp; beta_true = dgp.beta_mean
    cost_frac = dgp.unit_cost_frac

    def in_stock(df):
        return df[df["begin_inv"] > 0].reset_index(drop=True)

    tr_in = in_stock(tr_A); te_in = in_stock(te_A)
    pilot = tr_in[tr_in["regime"] == "pilot"].reset_index(drop=True)
    adaptive = tr_in[tr_in["regime"] == "adaptive"].reset_index(drop=True)

    facts = {
        "overall": sim.stylised_facts(tr_A, train_styles),
        "pilot": sim.stylised_facts(tr_A[tr_A["regime"] == "pilot"], train_styles),
        "adaptive": sim.stylised_facts(tr_A[tr_A["regime"] == "adaptive"], train_styles),
        "test_overall": sim.stylised_facts(te_A, test_styles),
        "regime_counts": {k: int(v) for k, v in
                          tr_A.groupby("regime")["style_id"].nunique().items()},
        "test_regime_counts": {k: int(v) for k, v in
                               te_A.groupby("regime")["style_id"].nunique().items()},
        "calendars": sim.CALENDARS,
        "calendar_probs": sim.CALENDAR_PROBS.tolist(),
        "gamma": gamma_true.tolist(),
    }

    # ------------------------------------------------------------ estimation
    tic("Estimation: pooled / FE / naive / EM ...")
    panel_all = est.Panel(tr_in)
    panel_pilot = est.Panel(pilot)
    panel_adaptive = est.Panel(adaptive)

    pooled = est.fit_poisson_fe(panel_all, fe=False)
    fe_pois_all = est.fit_poisson_fe(panel_all, fe=True)
    fe_nb_all = est.fit_nb_fe_uncensored(panel_all, fe_pois_all["alpha"], fe_pois_all["beta"], 3.0)
    a_p, g_p = recenter(fe_nb_all["alpha"], fe_nb_all["gamma"])
    fe_nb_all["alpha"], fe_nb_all["gamma"] = a_p, g_p

    fe_pois_pilot = est.fit_poisson_fe(panel_pilot, fe=True)
    naive_raw = est.fit_nb_fe_uncensored(panel_pilot, fe_pois_pilot["alpha"],
                                         fe_pois_pilot["beta"], 3.0)

    tic("EM fit on pilot styles ...")
    em_raw = est.em_censored_nb(panel_pilot, naive_raw["alpha"], naive_raw["gamma"],
                                naive_raw["beta"], naive_raw["k"], max_iter=80, tol=1e-9)
    # profile likelihood CIs (must use the raw corner-constrained parameterisation)
    tic("Profile likelihood CI for EM beta ...")
    prof_em, lo_em, hi_em = est.profile_beta(panel_pilot, em_raw, step=0.03, crit=3.8415,
                                             max_steps=30, verbose=False)
    prof_em.to_csv(OUT / "profile_em.csv", index=False)
    tic(f"  EM beta={em_raw['beta']:.4f}, CI: [{lo_em:.4f}, {hi_em:.4f}]")
    tic("Profile likelihood CI for naive NB beta ...")
    prof_nv, lo_nv, hi_nv = est.profile_beta_naive(panel_pilot, naive_raw, step=0.03,
                                                   crit=3.8415, max_steps=30)
    prof_nv.to_csv(OUT / "profile_naive.csv", index=False)
    tic(f"  naive NB beta={naive_raw['beta']:.4f}, CI: [{lo_nv:.4f}, {hi_nv:.4f}]")

    # recentre gamma to a zero-mean week effect (lambda is invariant)
    em = dict(em_raw); naive_nb = dict(naive_raw)
    a_e, g_e = recenter(em_raw["alpha"], em_raw["gamma"])
    em["alpha"], em["gamma"] = a_e, g_e
    a_n, g_n = recenter(naive_raw["alpha"], naive_raw["gamma"])
    naive_nb["alpha"], naive_nb["gamma"] = a_n, g_n
    em["hist"].to_csv(OUT / "em_history.csv", index=False)
    tic(f"  EM converged in {em['n_iter']} iterations, beta={em['beta']:.4f}, k={em['k']:.3f}")

    # also naive NB fit on adaptive styles (for context on endogeneity)
    fe_pois_adapt = est.fit_poisson_fe(panel_adaptive, fe=True)
    naive_nb_adapt = est.fit_nb_fe_uncensored(panel_adaptive, fe_pois_adapt["alpha"],
                                              fe_pois_adapt["beta"], 3.0)

    estimation = {
        "truth_beta": beta_true, "truth_k": k_true,
        "n_pilot_styles": panel_pilot.S, "n_pilot_rows": panel_pilot.n,
        "n_pilot_censored": int(panel_pilot.cens.sum()),
        "n_all_styles": panel_all.S, "n_all_rows": panel_all.n,
        "n_all_censored": int(panel_all.cens.sum()),
        "pooled_poisson_all": {"beta": float(pooled["beta"])},
        "fe_poisson_all": {"beta": float(fe_pois_all["beta"])},
        "fe_nb_all": {"beta": float(fe_nb_all["beta"]), "k": float(fe_nb_all["k"])},
        "fe_poisson_pilot": {"beta": float(fe_pois_pilot["beta"])},
        "naive_nb_pilot": {"beta": float(naive_nb["beta"]), "k": float(naive_nb["k"]),
                           "ci_lo": float(lo_nv), "ci_hi": float(hi_nv),
                           "loglik_naive": float(naive_nb["loglik_naive"])},
        "em_nb_pilot": {"beta": float(em["beta"]), "k": float(em["k"]),
                        "ci_lo": float(lo_em), "ci_hi": float(hi_em),
                        "loglik": float(em["loglik"]), "n_iter": int(em["n_iter"])},
        "fe_poisson_adaptive": {"beta": float(fe_pois_adapt["beta"])},
        "naive_nb_adaptive": {"beta": float(naive_nb_adapt["beta"]),
                              "k": float(naive_nb_adapt["k"])},
        "gamma_em": g_e.tolist(), "gamma_naive": g_n.tolist(), "gamma_true": gamma_true.tolist(),
        "gamma_all": recenter(fe_nb_all["alpha"], fe_nb_all["gamma"])[1].tolist(),
    }
    # parameter recovery summary
    gamma_rmse_em = float(np.sqrt(np.mean((g_e - gamma_true) ** 2)))
    gamma_rmse_naive = float(np.sqrt(np.mean((g_n - gamma_true) ** 2)))
    estimation["gamma_rmse_em"] = gamma_rmse_em
    estimation["gamma_rmse_naive"] = gamma_rmse_naive

    # --------------------------------------- test-style alpha estimates (Season A)
    tic("Estimating style-level demand levels on held-out styles ...")
    alpha_em_test, alpha_naive_test = [], []
    for sid, grp in te_in.groupby("style_id"):
        alpha_em_test.append(estimate_alpha_censored(grp, em["beta"], g_e, em["k"]))
        alpha_naive_test.append(estimate_alpha_naive(grp, naive_nb["beta"], g_n, naive_nb["k"]))
    alpha_em_test = np.array(alpha_em_test); alpha_naive_test = np.array(alpha_naive_test)
    ts = test_styles.sort_values("style_id").reset_index(drop=True)
    assert (np.sort(te_in["style_id"].unique()) == ts["style_id"].values).all()
    alpha_true_test = ts["alpha"].to_numpy()
    estimation["alpha_rmse_em"] = float(np.sqrt(np.mean((alpha_em_test - alpha_true_test) ** 2)))
    estimation["alpha_rmse_naive"] = float(np.sqrt(np.mean((alpha_naive_test - alpha_true_test) ** 2)))
    estimation["alpha_bias_em"] = float(np.mean(alpha_em_test - alpha_true_test))
    estimation["alpha_bias_naive"] = float(np.mean(alpha_naive_test - alpha_true_test))
    pd.DataFrame({"style_id": ts["style_id"], "alpha_true": alpha_true_test,
                  "alpha_em": alpha_em_test, "alpha_naive": alpha_naive_test}).to_csv(
        OUT / "alpha_estimates_test.csv", index=False)

    # ------------------------------------------------------ tuning baseline
    tic("Tuning fixed markdown schedule baseline on training styles ...")
    rng_tune = np.random.default_rng(data["eval_seed"] + 101)
    U_tune = rng_tune.random((len(train_styles), 6, T))
    scheds = dp.build_schedule_grid()
    tune_rows = []
    for name, sched in scheds:
        o = dp.run_policy("fixed", train_styles, beta_true, gamma_true, k_true, U_tune,
                          cost_frac=cost_frac, salvage_frac=dgp.salvage_frac, schedule=sched)
        tune_rows.append({"schedule": name, "cuts": [int(x) for x in sched],
                          "margin_mean": float(o["margin"].mean()),
                          "sellthrough": float((1 - o["leftover"] / train_styles["Q"].to_numpy()[:, None]).mean()),
                          "avg_price_sold": float(np.where(o["units_sold"] > 0,
                                                           o["revenue"] / np.maximum(o["units_sold"], 1) / train_styles["p0"].to_numpy()[:, None],
                                                           np.nan).mean())})
    tune_df = pd.DataFrame(tune_rows).sort_values("margin_mean", ascending=False).reset_index(drop=True)
    tune_df.to_csv(OUT / "schedule_tuning.csv", index=False)
    best = tune_df.iloc[0]
    best_sched = np.array(best["cuts"], dtype=int)
    tic(f"  Best fixed schedule: {best['schedule']}  (train margin {best['margin_mean']:.0f})")
    fixed_s30_w6 = dp.schedule_from_cuts([(6, 3)])
    fixed_s20_w4 = dp.schedule_from_cuts([(4, 2)])

    # -------------------------------------------------- policy evaluation (test)
    tic("Solving DPs and evaluating policies on held-out styles ...")
    Q_test = ts["Q"].to_numpy()
    dp_em_tables, dp_naive_tables, dp_oracle_tables = [], [], []
    for si in range(len(ts)):
        Q = int(Q_test[si])
        dp_em_tables.append(dp.solve_dp(alpha_em_test[si], Q, em["beta"], g_e, em["k"],
                                        cost_frac, dgp.salvage_frac)[1])
        dp_naive_tables.append(dp.solve_dp(alpha_naive_test[si], Q, naive_nb["beta"], g_n,
                                           naive_nb["k"], cost_frac, dgp.salvage_frac)[1])
        dp_oracle_tables.append(dp.solve_dp(alpha_true_test[si], Q, beta_true, gamma_true,
                                            k_true, cost_frac, dgp.salvage_frac)[1])

    rng_eval = np.random.default_rng(data["eval_seed"])
    U = rng_eval.random((len(ts), R_EVAL, T))
    u_heur = np.random.default_rng(data["eval_seed"] + 7).random((len(ts), R_EVAL, T - 1))

    policies = {}
    policies["No markdown"] = dp.run_policy("none", ts, beta_true, gamma_true, k_true, U,
                                            cost_frac, dgp.salvage_frac)
    policies["Fixed 30% at wk 6"] = dp.run_policy("fixed", ts, beta_true, gamma_true, k_true, U,
                                                  cost_frac, dgp.salvage_frac, schedule=fixed_s30_w6)
    policies["Fixed 20% at wk 4"] = dp.run_policy("fixed", ts, beta_true, gamma_true, k_true, U,
                                                  cost_frac, dgp.salvage_frac, schedule=fixed_s20_w4)
    policies["Tuned two-step"] = dp.run_policy("fixed", ts, beta_true, gamma_true, k_true, U,
                                               cost_frac, dgp.salvage_frac, schedule=best_sched)
    policies["Historical heuristic"] = dp.run_policy("heuristic", ts, beta_true, gamma_true, k_true, U,
                                                     cost_frac, dgp.salvage_frac, u_heur=u_heur)
    policies["Cover rule"] = dp.run_policy("cover", ts, beta_true, gamma_true, k_true, U,
                                           cost_frac, dgp.salvage_frac,
                                           alpha_model=alpha_em_test,
                                           params_model=(em["beta"], g_e, em["k"]))
    policies["Myopic"] = dp.run_policy("myopic", ts, beta_true, gamma_true, k_true, U,
                                       cost_frac, dgp.salvage_frac,
                                       alpha_model=alpha_em_test,
                                       params_model=(em["beta"], g_e, em["k"]))
    policies["DP - naive"] = dp.run_policy("table", ts, beta_true, gamma_true, k_true, U,
                                           cost_frac, dgp.salvage_frac, dp_tables=dp_naive_tables)
    policies["DP - EM"] = dp.run_policy("table", ts, beta_true, gamma_true, k_true, U,
                                        cost_frac, dgp.salvage_frac, dp_tables=dp_em_tables)
    policies["DP - oracle"] = dp.run_policy("table", ts, beta_true, gamma_true, k_true, U,
                                            cost_frac, dgp.salvage_frac, dp_tables=dp_oracle_tables)

    # save per-style summaries and overall summary
    style_rows = []; summary_rows = []
    tuned = policies["Tuned two-step"]
    tuned_style = tuned["margin"].mean(axis=1)
    for pname, o in policies.items():
        sdf = dp.summarize(o, ts)
        sdf.insert(0, "policy", pname)
        style_rows.append(sdf)
        summ = summarise_by_style(sdf, ts)
        summ["policy"] = pname
        # paired lift vs tuned two-step
        diff = (o["margin"] - tuned["margin"])            # (S, R)
        dstyle = diff.mean(axis=1)
        summ["margin_lift_vs_tuned_inr"] = float(diff.mean())
        summ["margin_lift_vs_tuned_pct"] = float(100 * diff.mean() / tuned["margin"].mean())
        summ["lift_ci_lo_inr"] = float(diff.mean() - 1.96 * dstyle.std(ddof=1) / np.sqrt(len(dstyle)))
        summ["lift_ci_hi_inr"] = float(diff.mean() + 1.96 * dstyle.std(ddof=1) / np.sqrt(len(dstyle)))
        summ["win_rate_vs_tuned"] = float((dstyle > 0).mean())
        # vs no markdown
        nomd = policies["No markdown"]
        diff0 = (o["margin"] - nomd["margin"]).mean(axis=1)
        summ["margin_lift_vs_nomd_pct"] = float(100 * (o["margin"].mean() - nomd["margin"].mean()) / nomd["margin"].mean())
        summ["win_rate_vs_nomd"] = float((diff0 > 0).mean())
        # regret vs oracle
        summ["regret_vs_oracle_pct"] = float(100 * (policies["DP - oracle"]["margin"].mean() - o["margin"].mean())
                                             / policies["DP - oracle"]["margin"].mean())
        summary_rows.append(summ)
    summary_df = pd.DataFrame(summary_rows).set_index("policy")
    summary_df.to_csv(OUT / "policy_summary.csv")
    pd.concat(style_rows, ignore_index=True).to_csv(OUT / "policy_by_style.csv", index=False)
    print(summary_df[["margin_mean", "margin_lift_vs_tuned_inr", "margin_lift_vs_tuned_pct",
                      "sellthrough", "avg_price", "share_marked_down", "win_rate_vs_tuned",
                      "regret_vs_oracle_pct"]].round(3).to_string())

    # ------------------------------------------- robustness: elasticity shift
    tic("Robustness: elasticity misspecification ...")
    rob_rows = []
    for beta_sc in (-2.25, -1.80, -1.35):
        tabs_or = [dp.solve_dp(alpha_true_test[si], int(Q_test[si]), beta_sc, gamma_true,
                               k_true, cost_frac, dgp.salvage_frac)[1] for si in range(len(ts))]
        res = {
            "No markdown": dp.run_policy("none", ts, beta_sc, gamma_true, k_true, U,
                                         cost_frac, dgp.salvage_frac),
            "Tuned two-step": dp.run_policy("fixed", ts, beta_sc, gamma_true, k_true, U,
                                            cost_frac, dgp.salvage_frac, schedule=best_sched),
            "DP - naive": dp.run_policy("table", ts, beta_sc, gamma_true, k_true, U,
                                        cost_frac, dgp.salvage_frac, dp_tables=dp_naive_tables),
            "DP - EM": dp.run_policy("table", ts, beta_sc, gamma_true, k_true, U,
                                     cost_frac, dgp.salvage_frac, dp_tables=dp_em_tables),
            "DP - oracle": dp.run_policy("table", ts, beta_sc, gamma_true, k_true, U,
                                         cost_frac, dgp.salvage_frac, dp_tables=tabs_or),
        }
        for pname, o in res.items():
            rob_rows.append({"beta_true": beta_sc, "policy": pname,
                             "margin_mean": float(o["margin"].mean()),
                             "sellthrough": float((1 - o["leftover"] / ts["Q"].to_numpy()[:, None]).mean()),
                             "share_marked_down": float((o["max_discount"].max(axis=1) > 1e-9).mean()),
                             "avg_price": float(np.where(o["units_sold"] > 0,
                                                         o["revenue"] / np.maximum(o["units_sold"], 1) / ts["p0"].to_numpy()[:, None],
                                                         np.nan).mean())})
    rob_beta = pd.DataFrame(rob_rows)
    orc = rob_beta[rob_beta.policy == "DP - oracle"].set_index("beta_true")["margin_mean"]
    rob_beta["regret_vs_oracle_pct"] = rob_beta.apply(
        lambda r: 100 * (orc[r["beta_true"]] - r["margin_mean"]) / orc[r["beta_true"]], axis=1)
    rob_beta.to_csv(OUT / "robustness_elasticity.csv", index=False)

    # ------------------------------------------- robustness: salvage value
    tic("Robustness: salvage value ...")
    sal_rows = []
    for sal in (0.0, 0.10, 0.25):
        tabs_em = [dp.solve_dp(alpha_em_test[si], int(Q_test[si]), em["beta"], g_e, em["k"],
                               cost_frac, sal)[1] for si in range(len(ts))]
        tabs_or = [dp.solve_dp(alpha_true_test[si], int(Q_test[si]), beta_true, gamma_true,
                               k_true, cost_frac, sal)[1] for si in range(len(ts))]
        res = {
            "No markdown": dp.run_policy("none", ts, beta_true, gamma_true, k_true, U,
                                         cost_frac, sal),
            "Tuned two-step": dp.run_policy("fixed", ts, beta_true, gamma_true, k_true, U,
                                            cost_frac, sal, schedule=best_sched),
            "DP - EM": dp.run_policy("table", ts, beta_true, gamma_true, k_true, U,
                                     cost_frac, sal, dp_tables=tabs_em),
            "DP - oracle": dp.run_policy("table", ts, beta_true, gamma_true, k_true, U,
                                         cost_frac, sal, dp_tables=tabs_or),
        }
        for pname, o in res.items():
            md = o["max_discount"].max(axis=1)
            sal_rows.append({"salvage_frac": sal, "policy": pname,
                             "margin_mean": float(o["margin"].mean()),
                             "sellthrough": float((1 - o["leftover"] / ts["Q"].to_numpy()[:, None]).mean()),
                             "share_marked_down": float((md > 1e-9).mean()),
                             "avg_max_discount": float(o["max_discount"].max(axis=1).mean()),
                             "avg_price": float(np.where(o["units_sold"] > 0,
                                                         o["revenue"] / np.maximum(o["units_sold"], 1) / ts["p0"].to_numpy()[:, None],
                                                         np.nan).mean())})
    rob_sal = pd.DataFrame(sal_rows)
    rob_sal.to_csv(OUT / "robustness_salvage.csv", index=False)

    # ------------------------------------------------------------ save results
    results = {
        "meta": {"seed": SEED, "dgp": asdict(dgp), "pilot_share": data["pilot_share"],
                 "R_eval": R_EVAL, "eval_seed": data["eval_seed"],
                 "best_schedule": best["schedule"], "best_schedule_cuts": [int(x) for x in best["cuts"]],
                 "n_train_styles": int(len(train_styles)), "n_test_styles": int(len(ts))},
        "facts": facts,
        "estimation": estimation,
        "policy": summary_df.reset_index().to_dict(orient="records"),
        "tuning_top": tune_df.head(8).to_dict(orient="records"),
        "robustness_elasticity": rob_beta.to_dict(orient="records"),
        "robustness_salvage": rob_sal.to_dict(orient="records"),
        "train_baseline": {
            "no_markdown_margin": float(tune_df[tune_df.schedule == "No markdown"]["margin_mean"].iloc[0]),
            "best_fixed_margin": float(best["margin_mean"]),
        },
        "runtime_sec": time.time() - t_start,
    }
    with open(OUT / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    # cache the fitted objects for the DL benchmark and figures
    with open(CACHE / "data.pkl", "wb") as f:
        pickle.dump(dict(data=data, panel_pilot=panel_pilot, panel_all=panel_all,
                         naive_nb=naive_nb, em=em, alpha_em_test=alpha_em_test,
                         alpha_naive_test=alpha_naive_test, alpha_true_test=alpha_true_test,
                         gamma_em=g_e, gamma_naive=g_n, gamma_true=gamma_true,
                         ts=ts, U=U, best_sched=best_sched, results=results), f)
    tic(f"Done in {time.time() - t_start:.1f}s. Results in {OUT}")


if __name__ == "__main__":
    main()
