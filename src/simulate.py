"""Calibrated synthetic luxury-retail simulator for the XY Retail project report.

The simulator generates a panel of seasonal styles observed under a realistic
(but sub-optimal) planner markdown heuristic. Latent demand is Negative Binomial
with own-price elasticity and week seasonality; recorded sales are censored at
stock.

All random draws are seeded, so the whole report is reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

T = 12
PRICE_GRID = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
# Week-of-season effects on log demand (centred to sum to zero).
GAMMA_RAW = np.array([0.30, 0.15, 0.05, 0.00, -0.05, -0.10,
                      -0.12, -0.10, -0.02, 0.06, 0.14, 0.22])


@dataclass
class DGP:
    n_train: int = 600
    n_test: int = 300
    T: int = T
    beta_mean: float = -2.20       # own-price elasticity in log-log demand
    beta_sd: float = 0.0
    beta_clip: tuple = (-4.0, -0.50)
    k_disp: float = 2.5            # NB2 dispersion (Var = mu + mu^2 / k)
    inv_median: float = 40.0       # initial buy (units) median
    inv_sdlog: float = 0.45
    cover_median: float = 0.65     # E[D_full_price, season] / initial buy
    cover_sdlog: float = 0.60
    cover_clip: tuple = (0.20, 3.00)
    price0_median: float = 25000.0  # INR
    price0_sdlog: float = 0.40
    unit_cost_frac: float = 0.28   # unit cost as a fraction of full price
    salvage_frac: float = 0.0      # end-of-season salvage value fraction
    target_sellthrough: float = 0.85


def gamma_centred() -> np.ndarray:
    g = GAMMA_RAW - GAMMA_RAW.mean()
    return g


def draw_style_params(rng: np.random.Generator, n_styles: int, dgp: DGP) -> pd.DataFrame:
    gamma = gamma_centred()
    gamma_sum = np.exp(gamma).sum()
    beta = np.clip(rng.normal(dgp.beta_mean, dgp.beta_sd, n_styles), *dgp.beta_clip)
    Q = np.round(np.exp(rng.normal(np.log(dgp.inv_median), dgp.inv_sdlog, n_styles))).astype(int)
    Q = np.maximum(Q, 6)
    cover = np.clip(np.exp(rng.normal(np.log(dgp.cover_median), dgp.cover_sdlog, n_styles)), *dgp.cover_clip)
    # E[season demand at full price] = cover * Q  =>  exp(alpha) = cover*Q / sum_t exp(gamma_t)
    alpha = np.log(cover * Q / gamma_sum)
    p0 = np.exp(rng.normal(np.log(dgp.price0_median), dgp.price0_sdlog, n_styles))
    p0 = np.round(p0 / 100.0) * 100.0
    return pd.DataFrame({
        "style_id": np.arange(n_styles),
        "alpha": alpha,
        "beta": beta,
        "Q": Q,
        "cover": cover,
        "p0": p0,
        "unit_cost": dgp.unit_cost_frac * p0,
        "salvage": dgp.salvage_frac * p0,
    })


def demand_mean(alpha, gamma, beta, m):
    return np.exp(alpha + gamma + beta * np.log(m))


def nb2_params(lam: np.ndarray, k: float):
    """numpy negative_binomial(n, p) parameterisation: mean = n(1-p)/p."""
    p = k / (k + lam)
    return k, p


def simulate_season_heuristic(rng: np.random.Generator, styles: pd.DataFrame,
                              dgp: DGP, keep_latent: bool = True) -> pd.DataFrame:
    """Simulate one season per style under the historical planner heuristic.

    The planner starts at full price and marks down one or two notches (10 pp
    steps) when cumulative sales lag a forecast-based sell-through trajectory.
    Price for week t+1 is set after observing sales through week t, so it is
    predetermined with respect to the week t+1 demand shock.
    """
    gamma = gamma_centred()
    cumshare = np.cumsum(np.exp(gamma)) / np.exp(gamma).sum()
    rows = []
    for s in styles.itertuples(index=False):
        m_idx = 0  # index into PRICE_GRID, starts at full price
        inv = int(s.Q)
        cum_sales = 0
        for t in range(dgp.T):
            m = PRICE_GRID[m_idx]
            lam = float(demand_mean(s.alpha, gamma[t], s.beta, m))
            k, p = nb2_params(lam, dgp.k_disp)
            D = int(rng.negative_binomial(k, p))
            begin_inv = inv
            sales = min(D, inv) if inv > 0 else 0
            stockout = int(inv > 0 and D >= inv)
            inv = inv - sales
            cum_sales += sales
            rows.append({
                "style_id": int(s.style_id), "week": t + 1,
                "price_mult": m, "price": s.p0 * m,
                "begin_inv": begin_inv, "units_sold": sales, "end_inv": inv,
                "stockout": stockout,
                "latent_demand": D if keep_latent else np.nan,
                "lam_true": lam, "regime": "adaptive", "calendar": "adaptive",
            })
            # ---- planner sets next week's price -------------------------------
            if t == dgp.T - 1:
                break
            if inv <= 0:
                continue
            # forecast-based sell-through target for the cumulative season to date
            target_cum = dgp.target_sellthrough * s.cover * s.Q * cumshare[t]
            ratio = cum_sales / max(target_cum, 1e-9)
            notches = 0
            u = rng.random()
            if ratio < 0.55:
                notches = 2 if u < 0.50 else 1
            elif ratio < 0.85:
                notches = 1 if u < 0.60 else 0
            else:
                if (t + 1) >= 6 and u < 0.04:   # occasional planned promotion
                    notches = 1
            m_idx = min(len(PRICE_GRID) - 1, m_idx + notches)
    df = pd.DataFrame(rows)
    df["P0"] = df["style_id"].map(styles.set_index("style_id")["p0"])
    df["unit_cost"] = df["style_id"].map(styles.set_index("style_id")["unit_cost"])
    df["salvage"] = df["style_id"].map(styles.set_index("style_id")["salvage"])
    # Censored observation: week started with stock and ended with zero stock.
    df["censored"] = ((df["begin_inv"] > 0) & (df["end_inv"] == 0)).astype(int)
    return df


# Randomised markdown calendars used for the "pilot" styles. Their price path
# is drawn at season start, independently of realised demand (strictly exogenous
# conditional on style and week effects).
CALENDARS = {
    "C0_never":        [1.0] * 12,
    "C1_w4_10":        [1.0, 1.0, 1.0] + [0.9] * 9,
    "C2_w5_20":        [1.0] * 4 + [0.8] * 8,
    "C3_w6_30":        [1.0] * 5 + [0.7] * 7,
    "C4_w4_20_w8_40":  [1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.8] + [0.6] * 5,
    "C5_w3_30_w7_50":  [1.0, 1.0] + [0.7] * 4 + [0.5] * 6,
    "C6_w6_10_w10_40": [1.0] * 5 + [0.9] * 4 + [0.6] * 3,
}
CALENDAR_PROBS = np.array([0.14, 0.12, 0.16, 0.16, 0.16, 0.14, 0.12])


def simulate_season_calendar(rng: np.random.Generator, styles: pd.DataFrame,
                             dgp: DGP, keep_latent: bool = True) -> pd.DataFrame:
    """Simulate one season per style under a pre-committed (exogenous) calendar."""
    gamma = gamma_centred()
    names = list(CALENDARS.keys())
    rows = []
    for s in styles.itertuples(index=False):
        cal = names[int(rng.choice(len(names), p=CALENDAR_PROBS))]
        path = CALENDARS[cal]
        inv = int(s.Q)
        for t in range(dgp.T):
            m = path[t]
            lam = float(demand_mean(s.alpha, gamma[t], s.beta, m))
            k, p = nb2_params(lam, dgp.k_disp)
            D = int(rng.negative_binomial(k, p))
            begin_inv = inv
            sales = min(D, inv) if inv > 0 else 0
            stockout = int(inv > 0 and D >= inv)
            inv = inv - sales
            rows.append({
                "style_id": int(s.style_id), "week": t + 1,
                "price_mult": m, "price": s.p0 * m,
                "begin_inv": begin_inv, "units_sold": sales, "end_inv": inv,
                "stockout": stockout,
                "latent_demand": D if keep_latent else np.nan,
                "lam_true": lam, "regime": "pilot", "calendar": cal,
            })
    df = pd.DataFrame(rows)
    df["P0"] = df["style_id"].map(styles.set_index("style_id")["p0"])
    df["unit_cost"] = df["style_id"].map(styles.set_index("style_id")["unit_cost"])
    df["salvage"] = df["style_id"].map(styles.set_index("style_id")["salvage"])
    df["censored"] = ((df["begin_inv"] > 0) & (df["end_inv"] == 0)).astype(int)
    return df


def build_dataset(seed: int = 20261230, dgp: DGP | None = None,
                  pilot_share: float = 0.60):
    """Return dict with train/test style parameters, observed Season A panels."""
    dgp = dgp or DGP()
    rng = np.random.default_rng(seed)
    train_styles = draw_style_params(rng, dgp.n_train, dgp)
    test_styles = draw_style_params(rng, dgp.n_test, dgp)
    train_styles["split"] = "train"
    test_styles["split"] = "test"

    def one_season(styles):
        is_pilot = rng.random(len(styles)) < pilot_share
        df_adapt = simulate_season_heuristic(rng, styles[~is_pilot], dgp)
        df_pilot = simulate_season_calendar(rng, styles[is_pilot], dgp)
        df_adapt["calendar"] = "adaptive"
        return pd.concat([df_adapt, df_pilot], ignore_index=True)

    train_A = one_season(train_styles)
    test_A = one_season(test_styles)
    # Re-seed independent stream for evaluation seasons
    eval_seed = int(rng.integers(1, 2**31 - 1))
    return dict(dgp=asdict(dgp), gamma=gamma_centred(),
                train_styles=train_styles, test_styles=test_styles,
                train_A=train_A, test_A=test_A, eval_seed=eval_seed,
                pilot_share=pilot_share)


def stylised_facts(df: pd.DataFrame, styles: pd.DataFrame) -> dict:
    ob = df[df["begin_inv"] > 0]
    zeros_all = float((df["units_sold"] == 0).mean())
    zeros_obs = float((ob["units_sold"] == 0).mean())
    fact = {
        "rows": int(len(df)),
        "rows_in_stock": int(len(ob)),
        "styles": int(df["style_id"].nunique()),
        "zero_share_all": zeros_all,
        "zero_share_in_stock": zeros_obs,
        "censored_share_in_stock": float(ob["censored"].mean()),
        "censored_weeks": int(ob["censored"].sum()),
        "mean_units_sold": float(df["units_sold"].mean()),
        "median_units_sold": float(df["units_sold"].median()),
        "share_weeks_full_price": float((df["price_mult"] == 1.0).mean()),
        "share_weeks_discounted": float((df["price_mult"] < 1.0).mean()),
        "share_weeks_at_max_discount": float((df["price_mult"] == 0.5).mean()),
        "mean_discount_given_discounted": float(1 - df.loc[df["price_mult"] < 1, "price_mult"].mean()),
        "sellthrough": float(1 - df.groupby("style_id")["end_inv"].last().sum() / styles["Q"].sum()),
        "censored_share_by_price": ob.groupby("price_mult")["censored"].mean().to_dict(),
        "zero_share_by_price": ob.groupby("price_mult")["units_sold"].apply(lambda s: float((s == 0).mean())).to_dict(),
    }
    return fact


if __name__ == "__main__":
    data = build_dataset()
    dgp = DGP()
    print("gamma:", np.round(data["gamma"], 3))
    print("train styles:")
    ts = data["train_styles"]
    print(ts[["alpha", "beta", "Q", "cover", "p0"]].describe().round(3))
    print("beta train mean", ts["beta"].mean(), "sd", ts["beta"].std())
    print("beta test mean", data["test_styles"]["beta"].mean())
    print("stylised facts train:", stylised_facts(data["train_A"], ts))
    print("stylised facts test:", stylised_facts(data["test_A"], data["test_styles"]))
    print(data["train_A"].head(15).to_string())
