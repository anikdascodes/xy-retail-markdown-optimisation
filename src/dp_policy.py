"""Markdown optimisation: finite-horizon dynamic program and vectorised policy simulation.

State at the start of week t: remaining inventory i and last price index j
(prices are non-increasing, so the price index can only move *up*: PRICE_GRID is
descending, e.g. index 0 = full price, index 5 = 50% off). Action: choose
a >= j from PRICE_GRID.

Reward in units of full price p0:
    (m_a - cost_frac) * E[min(D, i)]     (gross margin on units sold)
Terminal value: salvage_frac * i.

D_st ~ NegBin(mean = exp(alpha + gamma_t + beta log m_a), size k)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

T = 12
PRICE_GRID = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
N_PRICES = len(PRICE_GRID)
DISCOUNT_OF_IDX = 1.0 - PRICE_GRID


def nb_pmf_tail(lam: float, k: float, Q: int):
    """pmf for d = 0..Q-1 and tail P(D >= Q) for NB2(mean lam, size k)."""
    p = k / (k + lam)
    d = np.arange(Q)
    pmf = stats.nbinom.pmf(d, k, p)
    tail = float(max(1.0 - pmf.sum(), 0.0))
    return pmf, tail


def _week_arrays(lam, k, Q):
    """Expected units sold e[i] and transition matrix M[i, i'] for i = 0..Q."""
    pmf, _ = nb_pmf_tail(lam, k, Q + 1)                 # d = 0..Q
    p_ge = 1.0 - np.concatenate([[0.0], np.cumsum(pmf)[:-1]])  # P(D >= i), i = 0..Q
    i_idx = np.arange(Q + 1)
    d = np.arange(Q + 1)
    e = np.concatenate([[0.0], np.cumsum(d * pmf)[:-1]]) + i_idx * p_ge
    M = np.zeros((Q + 1, Q + 1))
    M[:, 0] = p_ge
    for ip in range(1, Q + 1):
        M[ip:, ip] = pmf[0:Q + 1 - ip]
    return e, M


def solve_dp(alpha: float, Q: int, beta: float, gamma: np.ndarray, k: float,
             cost_frac: float = 0.35, salvage_frac: float = 0.0,
             price_grid: np.ndarray = PRICE_GRID):
    """Backward induction. Returns value (in p0 units) at (t=0, i=Q, j=0) and
    policy[t, i, j] = optimal action index at week t given inventory i and last price j."""
    Tn = len(gamma)
    Q = int(Q)
    V = np.tile((salvage_frac * np.arange(Q + 1))[:, None], (1, N_PRICES))
    policy = np.zeros((Tn, Q + 1, N_PRICES), dtype=np.int8)
    for t in range(Tn - 1, -1, -1):
        W = np.empty((Q + 1, N_PRICES))
        for a in range(N_PRICES):
            m = price_grid[a]
            lam = float(np.exp(alpha + gamma[t] + beta * np.log(m)))
            e, M = _week_arrays(lam, k, Q)
            W[:, a] = (m - cost_frac) * e + M @ V[:, a]
        # action a >= j  ->  suffix argmax over a
        cum_best = np.maximum.accumulate(W[:, ::-1], axis=1)[:, ::-1]
        arg_best = np.zeros_like(W, dtype=np.int8)
        arg_best[:, N_PRICES - 1] = N_PRICES - 1
        for j in range(N_PRICES - 2, -1, -1):
            better = W[:, j] > cum_best[:, j + 1] + 1e-12
            arg_best[:, j] = np.where(better, j, arg_best[:, j + 1])
        arg_best[0, :] = np.arange(N_PRICES, dtype=np.int8)   # no stock: keep price
        V = cum_best
        policy[t] = arg_best
    return float(V[Q, 0]), policy


def schedule_from_cuts(cuts, Tn: int = T):
    """cuts: list of (start_week_1based, price_index). Returns price index path."""
    sched = np.zeros(Tn, dtype=int)
    for start, a in cuts:
        sched[start - 1:] = a
    return sched


def build_schedule_grid():
    """Deterministic markdown calendars for the tuned fixed-schedule baseline."""
    scheds = [("No markdown", np.zeros(T, dtype=int))]
    for w1 in (3, 4, 5, 6, 7):
        for d1, a1 in ((10, 1), (20, 2), (30, 3), (40, 4)):
            scheds.append((f"Single cut {d1}% at week {w1}", schedule_from_cuts([(w1, a1)])))
    for w1 in (4, 5, 6):
        for d1, a1 in ((10, 1), (20, 2)):
            for w2 in (8, 9, 10):
                for d2, a2 in ((30, 3), (40, 4), (50, 5)):
                    scheds.append((f"Two-step {d1}% wk{w1} -> {d2}% wk{w2}",
                                   schedule_from_cuts([(w1, a1), (w2, a2)])))
    return scheds


# ----------------------------------------------------------------------------
# Vectorised simulator across styles x replications
# ----------------------------------------------------------------------------
def _style_week_tables(alpha, Q, beta, gamma, k):
    """Expected units sold e[t, a, i] and immediate margin tables."""
    Tn = len(gamma)
    e_tab = np.zeros((Tn, N_PRICES, Q + 1))
    for t in range(Tn):
        for a in range(N_PRICES):
            lam = float(np.exp(alpha + gamma[t] + beta * np.log(PRICE_GRID[a])))
            e, _ = _week_arrays(lam, k, Q)
            e_tab[t, a] = e
    return e_tab


def run_policy(kind: str, styles: pd.DataFrame, beta: float, gamma: np.ndarray, k: float,
               U: np.ndarray, cost_frac: float = 0.35, salvage_frac: float = 0.0,
               schedule=None, dp_tables=None, alpha_model=None,
               params_model=None, u_heur=None, target: float = 0.85):
    """Simulate one season per style x replication under a policy.

    kind in {"none", "fixed", "heuristic", "cover", "myopic", "table"}.
    U: shape (S, R, T) uniforms shared across policies (common random numbers).
    Returns dict of arrays shape (S, R).
    """
    S, R, Tn = U.shape
    gamma = np.asarray(gamma, dtype=float)
    cumshare = np.cumsum(np.exp(gamma)) / np.exp(gamma).sum()
    out = {m: np.zeros((S, R)) for m in
           ("margin", "units_sold", "leftover", "revenue", "stockout_weeks",
            "max_discount", "avg_price", "first_markdown_week")}
    styles = styles.reset_index(drop=True)

    for si in range(S):
        alpha = float(styles.at[si, "alpha"])
        Q = int(styles.at[si, "Q"])
        p0 = float(styles.at[si, "p0"])
        cover = float(styles.at[si, "cover"]) if "cover" in styles.columns else 1.0

        i = np.full(R, Q, dtype=float)
        j = np.zeros(R, dtype=int)
        cum = np.zeros(R)
        margin = np.zeros(R); sold = np.zeros(R); rev = np.zeros(R)
        som = np.zeros(R); min_m = np.ones(R); first_md = np.zeros(R)

        margin_tab = rem_tab = None
        if kind in ("cover", "myopic"):
            am = float(alpha_model[si])
            bm, gm, km = params_model
            e_tab = _style_week_tables(am, Q, bm, gm, km)
            margin_tab = e_tab * (PRICE_GRID[None, :, None] - cost_frac)
            if kind == "cover":
                rem_tab = np.zeros((Tn, N_PRICES))
                for a in range(N_PRICES):
                    lam_t = np.exp(am + gm + bm * np.log(PRICE_GRID[a]))
                    rem_tab[:, a] = np.cumsum(lam_t[::-1])[::-1]

        for t in range(Tn):
            if kind == "none":
                a = np.zeros(R, dtype=int)
            elif kind == "fixed":
                a = np.full(R, int(schedule[t]))
            elif kind == "table":
                a = dp_tables[si][t][i.astype(int), j].astype(int)
            elif kind == "cover":
                cond = (i > 1.10 * rem_tab[t, j]) & (j < N_PRICES - 1) & (i > 0)
                a = np.where(cond, j + 1, j)
            elif kind == "myopic":
                vals = margin_tab[t][:, i.astype(int)].T          # (R, 6)
                allowed = np.arange(N_PRICES)[None, :] >= j[:, None]
                vals = np.where(allowed, vals, -np.inf)
                a = np.argmax(vals, axis=1)
            elif kind == "heuristic":
                a = j.copy()
                if t > 0:
                    ratio = cum / np.maximum(target * cover * Q * cumshare[t - 1], 1e-9)
                    u = u_heur[si, :, t - 1]
                    notches = np.zeros(R, dtype=int)
                    notches = np.where(ratio < 0.55, np.where(u < 0.50, 2, 1), notches)
                    notches = np.where((ratio >= 0.55) & (ratio < 0.85),
                                       np.where(u < 0.60, 1, 0), notches)
                    notches = np.where((ratio >= 0.85) & (t >= 6) & (u < 0.04), 1, notches)
                    a = np.minimum(N_PRICES - 1, j + notches)
                a = np.where(i <= 0, j, a)
            else:
                raise ValueError(kind)

            m = PRICE_GRID[a]
            lam = np.exp(alpha + gamma[t] + beta * np.log(m))
            p = k / (k + lam)
            D = stats.nbinom.ppf(U[si, :, t], k, p)
            D = np.nan_to_num(D, nan=0.0, posinf=0.0)
            D = np.where(i > 0, D, 0.0)
            sales = np.minimum(D, i)
            stockout = (i > 0) & (D >= i)
            margin += (m - cost_frac) * p0 * sales
            rev += m * p0 * sales
            sold += sales
            som += stockout
            new_md = (a > 0) & (first_md == 0)
            first_md = np.where(new_md, t + 1, first_md)
            min_m = np.minimum(min_m, m)
            i = i - sales
            cum = cum + sales
            j = a

        margin += salvage_frac * p0 * i
        out["margin"][si] = margin
        out["units_sold"][si] = sold
        out["leftover"][si] = i
        out["revenue"][si] = rev
        out["stockout_weeks"][si] = som
        out["max_discount"][si] = 1.0 - min_m
        out["avg_price"][si] = np.where(sold > 0, rev / np.maximum(sold, 1) / p0, 0.0)
        out["first_markdown_week"][si] = first_md
    return out


def summarize(out: dict, styles: pd.DataFrame, R: int | None = None) -> pd.DataFrame:
    """Per-style averages of a simulation output."""
    df = pd.DataFrame({"style_id": styles["style_id"].values})
    for m, arr in out.items():
        df[m] = arr.mean(axis=1)
    df["sellthrough"] = 1.0 - df["leftover"] / styles["Q"].values
    return df
