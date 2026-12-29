"""Monte Carlo study of estimator bias across independent simulated datasets.

Run: python src/mc_bias.py   (about 1 minute)
"""
from __future__ import annotations
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import simulate as sim
import estimation as est

SEEDS = [20261230, 11, 22, 33, 44, 55, 66, 77]
OUT = ROOT / "outputs"


def main():
    dgp = sim.DGP()
    rows = []
    for seed in SEEDS:
        d = sim.build_dataset(seed=seed, dgp=dgp, pilot_share=0.60)
        tr_in = d["train_A"]; tr_in = tr_in[tr_in["begin_inv"] > 0].reset_index(drop=True)
        pilot = tr_in[tr_in["regime"] == "pilot"].reset_index(drop=True)
        pan = est.Panel(pilot); pan_all = est.Panel(tr_in)
        pooled = est.fit_poisson_fe(pan_all, fe=False)
        pfe_all = est.fit_poisson_fe(pan_all, fe=True)
        nb_all = est.fit_nb_fe_uncensored(pan_all, pfe_all["alpha"], pfe_all["beta"], 3.0)
        pfe = est.fit_poisson_fe(pan, fe=True)
        naive = est.fit_nb_fe_uncensored(pan, pfe["alpha"], pfe["beta"], 3.0)
        em = est.em_censored_nb(pan, naive["alpha"], naive["gamma"], naive["beta"], naive["k"], max_iter=60)
        rows.append(dict(seed=seed, pooled_poisson=float(pooled["beta"]),
                         fe_poisson_all=float(pfe_all["beta"]), fe_nb_all=float(nb_all["beta"]),
                         pilot_fe_poisson=float(pfe["beta"]), pilot_naive_nb=float(naive["beta"]),
                         pilot_naive_k=float(naive["k"]), pilot_em_nb=float(em["beta"]),
                         pilot_em_k=float(em["k"]),
                         cens_share=float(pan.cens.mean()),
                         n_pilot_styles=int(pan.S)))
        print(f"seed {seed}: pooled={pooled['beta']:.3f} allFE_NB={nb_all['beta']:.3f} "
              f"pilot naive={naive['beta']:.3f} EM={em['beta']:.3f} k_EM={em['k']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mc_bias.csv", index=False)
    truth = dgp.beta_mean
    summ = {}
    for c in ["pooled_poisson", "fe_nb_all", "pilot_fe_poisson", "pilot_naive_nb", "pilot_em_nb"]:
        summ[c] = dict(mean=float(df[c].mean()), sd=float(df[c].std(ddof=1)),
                       bias=float(df[c].mean() - truth),
                       rmse=float(np.sqrt(np.mean((df[c] - truth) ** 2))))
    summ["truth"] = truth
    summ["n_datasets"] = len(df)
    summ["pilot_em_k_mean"] = float(df["pilot_em_k"].mean())
    summ["pilot_naive_k_mean"] = float(df["pilot_naive_k"].mean())
    with open(OUT / "mc_bias_summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    t0 = time.time(); main(); print(f"done in {time.time()-t0:.1f}s")
