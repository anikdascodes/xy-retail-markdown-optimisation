"""Estimation of price elasticity from stock-out-censored sales.

Model
-----
Latent weekly demand for style s in week t at price multiplier m_st:

    D_st ~ NegBin(mean = lam_st, size = k),   Var = lam + lam^2 / k
    log lam_st = alpha_s + gamma_t + beta * log(m_st)

Recorded sales are S_st = min(D_st, I_st). When a week starts with stock and
ends with zero stock the observation is right-censored: D_st >= S_st.

EM algorithm
------------
E-step: for censored rows build the truncated NB distribution of D | D >= s.
M-step: maximise the expected complete-data NB log-likelihood over
        (alpha, gamma, beta, k) with L-BFGS-B (analytic gradient).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, digamma, logsumexp


# ----------------------------------------------------------------------------
# Basic NB2 helpers
# ----------------------------------------------------------------------------
def nb_logpmf(y, lam, k):
    return (gammaln(y + k) - gammaln(k) - gammaln(y + 1.0)
            + k * np.log(k / (k + lam)) + y * np.log(lam / (k + lam)))


def nb_logsf(s, lam, k):
    """log P(D >= s) for NB2, by direct stable summation."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    sd = np.sqrt(lam + lam ** 2 / k)
    upper = np.ceil(s + 14.0 * sd + 80).astype(int)
    out = np.empty_like(s)
    for u in np.unique(upper):
        idx = np.where(upper == u)[0]
        d = np.arange(int(s[idx].min()), int(u) + 1)[None, :]
        lp = nb_logpmf(d, lam[idx][:, None], k)
        lp = np.where(d >= s[idx][:, None], lp, -np.inf)
        out[idx] = logsumexp(lp, axis=1)
    return out


def trunc_matrix(s, lam, k):
    """Padded matrix of the truncated distribution D | D >= s for each row.

    Returns D (float, 0 where padding), W (probabilities, 0 where padding),
    valid mask.  For row i, sum_d W[i,d] * f(d) is E[f(D) | D >= s_i].
    """
    s = np.asarray(s, dtype=float); lam = np.asarray(lam, dtype=float)
    m = len(s)
    sd = np.sqrt(lam + lam ** 2 / k)
    upper = np.ceil(s + 14.0 * sd + 80).astype(int)
    width = int((upper - s).max()) + 1
    D = np.zeros((m, width)); W = np.zeros((m, width)); valid = np.zeros((m, width), bool)
    for i in range(m):
        n = int(upper[i] - s[i]) + 1
        d = np.arange(int(s[i]), int(upper[i]) + 1)
        lp = nb_logpmf(d, lam[i], k)
        lp -= logsumexp(lp)
        w = np.exp(lp); w /= w.sum()
        D[i, :n] = d; W[i, :n] = w; valid[i, :n] = True
    return D, W, valid


def trunc_reduce(D, W, valid, k):
    """E[D] and E[digamma(D + k)] under the truncated distributions."""
    mean = (W * D).sum(axis=1)
    e_dig = (W * digamma(np.where(valid, D, 0.0) + k)).sum(axis=1)
    e_gam = (W * gammaln(np.where(valid, D, 0.0) + k)).sum(axis=1)
    return mean, e_dig, e_gam


# ----------------------------------------------------------------------------
# Panel container
# ----------------------------------------------------------------------------
class Panel:
    def __init__(self, df: pd.DataFrame):
        self.styles = np.sort(pd.unique(df["style_id"]))
        self.S = len(self.styles)
        self.T = int(df["week"].max())
        self.s_idx = pd.Categorical(df["style_id"], categories=self.styles).codes.astype(int)
        self.t_idx = (df["week"].to_numpy() - 1).astype(int)
        self.x = np.log(df["price_mult"].to_numpy(float))
        self.y = df["units_sold"].to_numpy(float)
        self.cens = df["censored"].to_numpy(int)
        self.begin_inv = df["begin_inv"].to_numpy(float)
        self.P0 = df["P0"].to_numpy(float)
        self.unit_cost = df["unit_cost"].to_numpy(float)
        self.salvage = df["salvage"].to_numpy(float)
        self.n = len(df)
        self.df = df.reset_index(drop=True)


def observed_loglik(y, cens, lam, k):
    ll = np.where(cens == 1, nb_logsf(y, lam, k), nb_logpmf(y, lam, k))
    return float(np.sum(ll))


def pack(alpha, gamma, beta, k):
    return np.concatenate([alpha, gamma[1:], [beta, np.log(k)]])


def unpack(theta, S, T):
    alpha = theta[:S]
    gamma = np.concatenate([[0.0], theta[S:S + T - 1]])
    beta = theta[S + T - 1]
    k = float(np.exp(theta[S + T]))
    return alpha, gamma, beta, k


# ----------------------------------------------------------------------------
# Naive Poisson estimators on recorded sales
# ----------------------------------------------------------------------------
def fit_poisson_fe(panel: Panel, fe: bool = True):
    S, T = panel.S, panel.T
    if fe:
        x0 = np.zeros(S + T); x0[S + T - 1] = -1.0

        def obj(theta):
            alpha = theta[:S]; gamma = np.concatenate([[0.0], theta[S:S + T - 1]]); beta = theta[S + T - 1]
            eta = alpha[panel.s_idx] + gamma[panel.t_idx] + beta * panel.x
            lam = np.exp(eta); r = panel.y - lam
            nll = float((lam - panel.y * eta).sum())
            g = np.zeros_like(theta)
            np.add.at(g[:S], panel.s_idx, r)
            tm = panel.t_idx > 0
            np.add.at(g[S:S + T - 1], panel.t_idx[tm] - 1, r[tm])
            g[S + T - 1] = float((r * panel.x).sum())
            return nll, -g
    else:
        x0 = np.zeros(T + 1); x0[T] = -1.0

        def obj(theta):
            gamma = np.concatenate([[0.0], theta[1:T]]); beta = theta[T]
            eta = theta[0] + gamma[panel.t_idx] + beta * panel.x
            lam = np.exp(eta); r = panel.y - lam
            nll = float((lam - panel.y * eta).sum())
            g = np.zeros_like(theta)
            g[0] = r.sum()
            tm = panel.t_idx > 0
            np.add.at(g[1:T], panel.t_idx[tm] - 1, r[tm])
            g[T] = float((r * panel.x).sum())
            return nll, -g

    res = minimize(obj, x0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=3000, ftol=1e-13, gtol=1e-8, maxls=60))
    th = res.x
    if fe:
        alpha, gamma, beta, _ = unpack(np.concatenate([th, [0.0]]), S, T)
        out = dict(alpha=alpha, gamma=gamma, beta=float(beta), k=np.nan, ok=bool(res.success))
    else:
        out = dict(intercept=float(th[0]), gamma=np.concatenate([[0.0], th[1:T]]),
                   beta=float(th[T]), k=np.nan, ok=bool(res.success))
    lam = poisson_lambda(panel, out, fe=fe)
    out["loglik"] = observed_loglik(panel.y, panel.cens, lam, 1e12)
    return out


def poisson_lambda(panel: Panel, est: dict, fe: bool = True):
    if fe:
        eta = est["alpha"][panel.s_idx] + est["gamma"][panel.t_idx] + est["beta"] * panel.x
    else:
        eta = est["intercept"] + est["gamma"][panel.t_idx] + est["beta"] * panel.x
    return np.exp(eta)


# ----------------------------------------------------------------------------
# Negative Binomial FE MLE (expected complete-data objective)
# ----------------------------------------------------------------------------
def nb_fe_objective(panel: Panel, d_tilde, D=None, W=None, valid=None,
                    beta_fixed=None, censor_mask=None):
    """Negative expected complete-data log-likelihood + analytic gradient.

    d_tilde[i] = E[D_i | obs].  For rows flagged in censor_mask the truncated
    distribution (D, W, valid) is used to evaluate E[gammaln(D + k)] and
    E[digamma(D + k)] exactly during the M-step.
    """
    S, T, n = panel.S, panel.T, panel.n
    s_idx, t_idx, x = panel.s_idx, panel.t_idx, panel.x
    tm = t_idx > 0
    y = panel.y
    if censor_mask is None:
        censor_mask = np.zeros(n, bool)
    unc = ~censor_mask
    n_cens = int(censor_mask.sum())
    lam_c_full = None
    if n_cens:
        Dc = np.where(valid, D, 0.0)

    def nll_grad(theta):
        alpha = theta[:S]
        gamma = np.concatenate([[0.0], theta[S:S + T - 1]])
        beta = theta[S + T - 1] if beta_fixed is None else beta_fixed
        k = float(np.exp(theta[S + T]))
        eta = alpha[s_idx] + gamma[t_idx] + beta * x
        lam = np.exp(eta)
        ll = float((d_tilde * eta).sum())
        ll += float((k * np.log(k) - (d_tilde + k) * np.log(k + lam)).sum())
        ll += float(gammaln(y[unc] + k).sum())
        if n_cens:
            ll += float((W * gammaln(Dc + k)).sum())
        ll -= n * gammaln(k)
        r = (d_tilde - lam) / (1.0 + lam / k)
        g = np.zeros_like(theta)
        np.add.at(g[:S], s_idx, r)
        np.add.at(g[S:S + T - 1], t_idx[tm] - 1, r[tm])
        if beta_fixed is None:
            g[S + T - 1] = float((r * x).sum())
        gk = digamma(d_tilde + k) - digamma(k) + np.log(k / (k + lam)) + 1.0 - (d_tilde + k) / (k + lam)
        if n_cens:
            lam_c = lam[censor_mask]
            e_dig = (W * digamma(Dc + k)).sum(axis=1)
            gk_c = e_dig - digamma(k) + np.log(k / (k + lam_c)) + 1.0 - (d_tilde[censor_mask] + k) / (k + lam_c)
            gk[censor_mask] = gk_c
        g[S + T] = k * float(gk.sum())   # d/d(log k) = k * d/dk
        return -ll / n, -g / n

    return nll_grad


def fit_nb_fe_uncensored(panel: Panel, alpha0, beta0=-1.0, k0=3.0):
    """Direct NB2 FE MLE on recorded sales (treats sales as demand)."""
    S, T = panel.S, panel.T
    theta0 = pack(alpha0, np.zeros(T), beta0, k0)
    fn = nb_fe_objective(panel, panel.y, beta_fixed=None,
                         censor_mask=np.zeros(panel.n, bool))
    res = minimize(fn, theta0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=6000, ftol=1e-13, gtol=1e-7, maxls=60, maxcor=30))
    alpha, gamma, beta, k = unpack(res.x, S, T)
    lam = np.exp(alpha[panel.s_idx] + gamma[panel.t_idx] + beta * panel.x)
    return dict(alpha=alpha, gamma=gamma, beta=float(beta), k=float(k),
                loglik=observed_loglik(panel.y, panel.cens, lam, k),
                loglik_naive=float(nb_logpmf(panel.y, lam, k).sum()),
                ok=bool(res.success), nit=int(res.nit))


def profile_beta_naive(panel: Panel, fit: dict, step: float = 0.03, crit: float = 3.8415,
                       max_steps: int = 40):
    """Profile likelihood CI for the naive (censoring-ignored) NB FE estimator."""
    S, T = panel.S, panel.T
    center = fit["beta"]; ll_hat = fit["loglik_naive"]
    zeros_mask = np.zeros(panel.n, bool)

    def run(beta_val, init):
        theta0 = pack(init["alpha"], init["gamma"], init["beta"], init["k"])
        fn = nb_fe_objective(panel, panel.y, beta_fixed=beta_val, censor_mask=zeros_mask)
        res = minimize(fn, theta0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=4000, ftol=1e-13, gtol=1e-7, maxls=60, maxcor=30))
        a, g, _, k = unpack(res.x, S, T)
        lam = np.exp(a[panel.s_idx] + g[panel.t_idx] + beta_val * panel.x)
        return dict(alpha=a, gamma=g, beta=float(beta_val), k=float(k),
                    loglik_naive=float(nb_logpmf(panel.y, lam, k).sum()))

    rows = []; bounds = {}
    for sign, name in ((-1, "lo"), (1, "hi")):
        prev = fit; b_inside = center; b_out = None
        for j in range(1, max_steps + 1):
            b = center + sign * step * j
            r = run(b, prev)
            lr = 2 * (ll_hat - r["loglik_naive"])
            rows.append(dict(beta=b, loglik=r["loglik_naive"], lr=lr))
            if lr > crit:
                b_out = b; break
            b_inside = b; prev = r
        if b_out is not None:
            lo, hi = (b_out, b_inside) if sign < 0 else (b_inside, b_out)
            init = prev
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                rm = run(mid, init)
                lrm = 2 * (ll_hat - rm["loglik_naive"])
                if lrm > crit:
                    (lo, hi) = (mid, hi) if sign < 0 else (lo, mid)
                else:
                    (lo, hi) = (lo, mid) if sign < 0 else (mid, hi)
                    init = rm
            bounds[name] = 0.5 * (lo + hi)
        else:
            bounds[name] = np.nan
    return pd.DataFrame(rows).sort_values("beta").reset_index(drop=True), bounds["lo"], bounds["hi"]


def em_censored_nb(panel: Panel, alpha0, gamma0, beta0, k0, max_iter=150, tol=1e-8,
                   verbose=False, beta_fixed=None):
    S, T = panel.S, panel.T
    alpha = alpha0.copy(); gamma = gamma0.copy(); beta = float(beta0); k = float(k0)
    theta = pack(alpha, gamma, beta, k)
    mc = panel.cens == 1
    n_cens = int(mc.sum())
    hist = []
    prev_ll = -np.inf
    s_c = panel.y[mc] if n_cens else np.zeros(0)
    D = W = valid = None
    for it in range(max_iter):
        lam = np.exp(alpha[panel.s_idx] + gamma[panel.t_idx] + beta * panel.x)
        ll = observed_loglik(panel.y, panel.cens, lam, k)
        # ---------------- E-step ----------------
        d_tilde = panel.y.astype(float).copy()
        if n_cens:
            D, W, valid = trunc_matrix(s_c, lam[mc], k)
            mean_c, _, _ = trunc_reduce(D, W, valid, k)
            d_tilde[mc] = mean_c
        # ---------------- M-step ----------------
        fn = nb_fe_objective(panel, d_tilde, D, W, valid,
                             beta_fixed=beta_fixed, censor_mask=mc)
        res = minimize(fn, theta, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=3000, ftol=1e-13, gtol=1e-7, maxls=60, maxcor=30))
        alpha_n, gamma_n, beta_n, k_n = unpack(res.x, S, T)
        if beta_fixed is not None:
            beta_n = float(beta_fixed)
        delta = float(np.max(np.abs(np.concatenate([alpha_n - alpha, gamma_n - gamma,
                                                    [beta_n - beta, k_n - k]]))))
        alpha, gamma, beta, k = alpha_n, gamma_n, beta_n, k_n
        theta = pack(alpha, gamma, beta, k)
        lam_new = np.exp(alpha[panel.s_idx] + gamma[panel.t_idx] + beta * panel.x)
        ll_new = observed_loglik(panel.y, panel.cens, lam_new, k)
        hist.append(dict(iter=it + 1, beta=float(beta), k=float(k), loglik=float(ll_new),
                         max_delta=delta, mstep_ok=bool(res.success)))
        plateau = abs(ll_new - prev_ll) < tol and delta < 1e-5
        prev_ll = ll_new
        if verbose and (it < 8 or it % 10 == 0 or plateau):
            print(f"  EM it {it+1:3d}  ll={ll_new:.3f}  beta={beta:.4f}  k={k:.3f}  delta={delta:.2e}")
        if plateau:
            break
    lam = np.exp(alpha[panel.s_idx] + gamma[panel.t_idx] + beta * panel.x)
    return dict(alpha=alpha, gamma=gamma, beta=float(beta), k=float(k),
                loglik=float(observed_loglik(panel.y, panel.cens, lam, k)),
                hist=pd.DataFrame(hist), n_iter=len(hist))


# ----------------------------------------------------------------------------
# Profile likelihood for beta
# ----------------------------------------------------------------------------
def profile_beta(panel: Panel, fit: dict, step: float = 0.03, crit: float = 3.8415,
                 max_steps: int = 40, verbose=False):
    """Profile likelihood over beta (other parameters re-optimised by EM)."""
    center = fit["beta"]; ll_hat = fit["loglik"]
    rows = []

    def run(beta_val, init):
        return em_censored_nb(panel, init["alpha"], init["gamma"], init["beta"], init["k"],
                              max_iter=60, tol=1e-8, beta_fixed=beta_val)

    bounds = {}
    for sign, name in ((-1, "lo"), (1, "hi")):
        prev = fit; b_inside = center; b_out = None
        for j in range(1, max_steps + 1):
            b = center + sign * step * j
            r = run(b, prev)
            lr = 2 * (ll_hat - r["loglik"])
            if verbose:
                print(f"   profile beta={b:.3f}  LR={lr:.3f}")
            rows.append(dict(beta=b, loglik=r["loglik"], lr=lr))
            if lr > crit:
                b_out = b; break
            b_inside = b; prev = r
        if b_out is not None:
            lo, hi = (b_out, b_inside) if sign < 0 else (b_inside, b_out)
            init = prev
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                rm = run(mid, init)
                lrm = 2 * (ll_hat - rm["loglik"])
                if lrm > crit:
                    (lo, hi) = (mid, hi) if sign < 0 else (lo, mid)
                else:
                    (lo, hi) = (lo, mid) if sign < 0 else (mid, hi)
                    init = rm
            bounds[name] = 0.5 * (lo + hi)
        else:
            bounds[name] = np.nan
    df = pd.DataFrame(rows).sort_values("beta").reset_index(drop=True)
    return df, bounds["lo"], bounds["hi"]
