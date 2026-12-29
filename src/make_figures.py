"""Generate all figures for the XY Retail project report.

Run: python src/make_figures.py
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import estimation as est
import dp_policy as dp
import simulate as sim

OUT = ROOT / "outputs"; FIG = ROOT / "figures"; CACHE = ROOT / "cache"
FIG.mkdir(exist_ok=True)

NAVY = "#12263A"; ORANGE = "#E4572E"; GREY = "#8B98A8"; TEAL = "#2A7F8F"
GOLD = "#C9962C"; LIGHT = "#E9EDF2"; RED = "#B23A48"; GREEN = "#3F7D58"
DIM = "#5C6B7A"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.labelsize": 9, "axes.edgecolor": "#B8C2CC",
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#E3E8ED",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": DIM,
    "ytick.color": DIM, "text.color": NAVY, "axes.labelcolor": DIM,
    "figure.dpi": 200, "savefig.dpi": 220, "savefig.bbox": "tight",
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})

with open(CACHE / "data.pkl", "rb") as f:
    C = pickle.load(f)
R = json.load(open(OUT / "results.json"))
facts = R["facts"]; E = R["estimation"]; meta = R["meta"]
tr_A = C["data"]["train_A"]; te_A = C["data"]["test_A"]
train_styles = C["data"]["train_styles"]; ts = C["ts"]
gamma_true = C["gamma_true"]; gamma_em = C["gamma_em"]; gamma_naive = C["gamma_naive"]
panel_pilot = C["panel_pilot"]; em = C["em"]; naive = C["naive_nb"]
alpha_em_test = C["alpha_em_test"]; alpha_naive_test = C["alpha_naive_test"]
alpha_true_test = C["alpha_true_test"]


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("saved", name)


# ============================================================ Fig 1: EDA
tr_in_all = tr_A[tr_A["begin_inv"] > 0]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
ax = axes[0]
y = tr_in_all["units_sold"].to_numpy()
vals, counts = np.unique(np.minimum(y, 13), return_counts=True)
share = counts / counts.sum()
colors = [ORANGE if v == 0 else NAVY for v in vals]
ax.bar(vals, share * 100, color=colors, width=0.78)
ax.set_xticks(range(0, 14))
ax.set_xticklabels([str(v) for v in range(0, 13)] + ["13+"])
ax.set_xlabel("Units recorded sold in a style-week (in stock)")
ax.set_ylabel("% of style-weeks")
ax.set_title("A. Weekly sales: sparse and mostly small", loc="left")
zero_share = facts["overall"]["zero_share_in_stock"] * 100
ax.annotate(f"{zero_share:.0f}% of in-stock\nstyle-weeks record zero sales",
            xy=(0.25, share[0] * 100), xytext=(3.0, share[0] * 100 + 1.5),
            fontsize=7.5, color=ORANGE, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0))
ax.set_ylim(0, share[0] * 100 + 6)

ax = axes[1]
cby = {float(k): v for k, v in facts["overall"]["censored_share_by_price"].items()}
xs = sorted(cby, reverse=True)
vals = [cby[x] * 100 for x in xs]
cols = [ORANGE if x <= 0.6 else (TEAL if x <= 0.8 else NAVY) for x in xs]
ax.bar([f"{x:.1f}" for x in xs], vals, color=cols, width=0.72)
for xi, v in zip(range(len(xs)), vals):
    ax.text(xi, v + 0.7, f"{v:.0f}%", ha="center", fontsize=7.5, color=DIM)
ax.set_xlabel("Price multiplier (fraction of full price)")
ax.set_ylabel("% of in-stock weeks censored")
ax.set_title("B. Stock-outs hide demand at low prices", loc="left")
ax.set_ylim(0, max(vals) + 9)
ax.annotate("Stock-out: demand ≥ stock,\nrecorded sales stop at stock",
            xy=(4.7, vals[-1] + 1), xytext=(1.1, max(vals) + 2.5), fontsize=7.3, color=DIM,
            arrowprops=dict(arrowstyle="->", color=DIM, lw=0.9))
fig.tight_layout(w_pad=3.0)
save(fig, "fig01_eda.png")

# ============================================================ Fig 2: histories
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
price_cols = {1.0: "#DCE3EA", 0.9: "#B9C7D4", 0.8: "#8FA6B8", 0.7: "#5C7A93", 0.6: TEAL, 0.5: ORANGE}
for ax, reg, title in [(axes[0], "pilot", "A. Pilot styles: pre-set calendars"),
                       (axes[1], "adaptive", "B. Others: planner reacts to sales")]:
    sub = tr_A[(tr_A["regime"] == reg) & (tr_A["begin_inv"] > 0)]
    tab = (sub.groupby(["week", "price_mult"]).size().unstack(fill_value=0))
    tab = tab.div(tab.sum(axis=1), axis=0) * 100
    weeks = tab.index.to_numpy()
    bottom = np.zeros(len(tab))
    for p in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
        if p in tab.columns:
            ax.bar(weeks, tab[p].to_numpy(), bottom=bottom, color=price_cols[p],
                   width=0.82, label=f"{p:.1f}", edgecolor="white", linewidth=0.4)
            bottom += tab[p].to_numpy()
    ax.set_title(title, loc="left", fontsize=9.3)
    ax.set_xlabel("Week of season")
    ax.set_xticks(range(1, 13))
axes[0].set_ylabel("% of in-stock style-weeks")
handles = [Patch(facecolor=price_cols[p], label=f"{p:.1f}×") for p in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]]
axes[1].legend(handles=handles, title="Price", ncol=2, fontsize=7, title_fontsize=7.5,
               loc="lower left", bbox_to_anchor=(1.01, 0.0))
fig.tight_layout(w_pad=2.4)
save(fig, "fig02_price_histories.png")

# ============================================================ Fig 3: elasticity forest
rows = [
    ("Pooled Poisson\n(no style/week effects)", E["pooled_poisson_all"]["beta"], None, None, GREY),
    ("FE NB, all history\n(naive, endogenous timing)", E["fe_nb_all"]["beta"], None, None, GREY),
    ("FE Poisson, pilot only\n(exogenous prices, ignores censoring)", E["fe_poisson_pilot"]["beta"], None, None, TEAL),
    ("FE NB, pilot only\n(ignores censoring)", E["naive_nb_pilot"]["beta"],
     E["naive_nb_pilot"]["ci_lo"], E["naive_nb_pilot"]["ci_hi"], TEAL),
    ("Censored NB FE with EM\n(pilot only)", E["em_nb_pilot"]["beta"],
     E["em_nb_pilot"]["ci_lo"], E["em_nb_pilot"]["ci_hi"], ORANGE),
]
fig, ax = plt.subplots(figsize=(7.4, 2.9))
ys = np.arange(len(rows))[::-1]
for k_i, (yv, (lab, b, lo, hi, col)) in enumerate(zip(ys, rows)):
    if lo is not None:
        ax.plot([lo, hi], [yv, yv], color=col, lw=6.0, solid_capstyle="round", alpha=0.30)
        ax.plot([lo, hi], [yv, yv], "|", color=col, ms=11, mew=1.8)
    ax.plot(b, yv, "o", color=col, ms=8, zorder=3)
    if lo is not None:
        ax.text(b, yv + 0.27, f"{b:.2f}   [{lo:.2f}, {hi:.2f}]", ha="center", fontsize=8.0,
                color=col, fontweight="bold", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
    else:
        ax.text(b, yv + 0.27, f"{b:.2f}", ha="center", fontsize=8.4, color=col, fontweight="bold")
ax.axvline(E["truth_beta"], color=NAVY, ls="--", lw=1.3)
ax.text(E["truth_beta"] - 0.04, len(rows) - 0.32, f"true elasticity  {E['truth_beta']:.2f}",
        color=NAVY, fontsize=8, fontweight="bold", ha="right")
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
ax.set_xlabel("Own-price elasticity  β  (log demand on log price)")
ax.set_xlim(-2.95, -1.25)
ax.set_ylim(-0.55, len(rows) - 0.05)
ax.grid(axis="y", visible=False)
ax.text(0.985, 0.04, "95% profile-likelihood intervals shown.  Naive NB on adaptive-only styles:  β = −6.43 (off scale)",
        transform=ax.transAxes, ha="right", fontsize=7.0, color=DIM, style="italic")
fig.tight_layout()
save(fig, "fig03_elasticity_estimates.png")

# ============================================================ Fig 4: EM convergence
hist = pd.read_csv(OUT / "em_history.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
ax = axes[0]
ax.plot(hist["iter"], hist["loglik"], color=NAVY, lw=1.8, marker="o", ms=3.5)
ax.set_xlabel("EM iteration"); ax.set_ylabel("Observed data log-likelihood")
ax.set_title("A. Likelihood climbs monotonically")
ax.annotate(f"converged at iteration {len(hist)}\n(final ll = {hist['loglik'].iloc[-1]:,.0f})",
            xy=(hist["iter"].iloc[-1], hist["loglik"].iloc[-1]),
            xytext=(hist["iter"].iloc[len(hist) // 2], hist["loglik"].min()),
            fontsize=7.5, color=DIM,
            arrowprops=dict(arrowstyle="->", color=DIM, lw=0.9))
ax = axes[1]
ax.plot(hist["iter"], hist["beta"], color=ORANGE, lw=1.8, marker="o", ms=3.5)
ax.axhline(E["truth_beta"], color=NAVY, ls="--", lw=1.2)
ax.text(hist["iter"].iloc[len(hist) // 2], E["truth_beta"] - 0.035, "truth −2.20", color=NAVY, fontsize=7.5)
ax.set_xlabel("EM iteration"); ax.set_ylabel("Elasticity estimate  β")
ax.set_title("B. Elasticity moves from naive −1.88 to −2.19")
ax.set_ylim(-2.32, -1.80)
fig.tight_layout(w_pad=2.0)
save(fig, "fig04_em_convergence.png")

# ============================================================ Fig 5: demand recovery
s_idx, t_idx, x, y = panel_pilot.s_idx, panel_pilot.t_idx, panel_pilot.x, panel_pilot.y
cens = panel_pilot.cens
lam = np.exp(em["alpha"][s_idx] + em["gamma"][t_idx] + em["beta"] * x)
D, W, valid = est.trunc_matrix(y[cens == 1], lam[cens == 1], em["k"])
rec = y.astype(float).copy()
rec[cens == 1] = (W * D).sum(axis=1)
df_rec = panel_pilot.df.copy()
df_rec["recorded"] = y; df_rec["recovered"] = rec; df_rec["true"] = df_rec["latent_demand"]
df_rec["price_mult"] = np.exp(x)
by_price = df_rec.groupby("price_mult")[["recorded", "recovered", "true"]].mean()
cw = df_rec[df_rec["censored"] == 1]
recovery = {
    "n_censored": int((cens == 1).sum()),
    "mean_recorded_censored": float(cw["recorded"].mean()),
    "mean_recovered_censored": float(cw["recovered"].mean()),
    "mean_true_censored": float(cw["true"].mean()),
    "total_recorded_all": float(df_rec["recorded"].sum()),
    "total_recovered_all": float(df_rec["recovered"].sum()),
    "total_true_all": float(df_rec["true"].sum()),
    "by_price": by_price.to_dict(),
}
rec_total_gap = 100 * (recovery["total_true_all"] / recovery["total_recorded_all"] - 1)
rec_fixed_gap = 100 * (recovery["total_true_all"] / recovery["total_recovered_all"] - 1)
recovery["total_understatement_pct"] = rec_total_gap
recovery["residual_understatement_pct"] = rec_fixed_gap
with open(OUT / "demand_recovery.json", "w") as f:
    json.dump(recovery, f, indent=2, default=float)

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.55, 1]))
ax = axes[0]
xs = np.arange(len(by_price)); w = 0.27
ax.bar(xs - w, by_price["recorded"], width=w, color=GREY, label="Recorded sales")
ax.bar(xs, by_price["recovered"], width=w, color=ORANGE, label="EM-recovered demand")
ax.bar(xs + w, by_price["true"], width=w, color=NAVY, label="True latent demand")
ax.set_xticks(xs); ax.set_xticklabels([f"{p:.1f}" for p in by_price.index])
ax.set_xlabel("Price multiplier"); ax.set_ylabel("Mean units per style-week")
ax.set_title("A. Censoring gap opens at low prices; EM closes it", fontsize=9.3)
ax.legend(fontsize=7, loc="upper right")
ax.set_ylim(0, by_price["true"].max() * 1.25)
ax = axes[1]
vals = [cw["recorded"].mean(), cw["recovered"].mean(), cw["true"].mean()]
bars = ax.bar(["Recorded\nsales", "EM\nrecovered", "True\nlatent"], vals, color=[GREY, ORANGE, NAVY], width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
ax.set_ylabel("Mean units in censored week")
ax.set_title(f"B. Censored weeks only (n = {recovery['n_censored']})")
ax.set_ylim(0, max(vals) * 1.22)
fig.tight_layout(w_pad=2.0)
save(fig, "fig05_demand_recovery.png")

# ============================================================ Fig 6: DP policy maps
# pick two representative styles: one clearly overstocked, one typical
cover_ts = ts["cover"].to_numpy(); Q_ts = ts["Q"].to_numpy()
cand_over = np.where((cover_ts > 0.33) & (cover_ts < 0.42) & (Q_ts >= 45) & (Q_ts <= 65))[0]
si_over = int(cand_over[0]) if len(cand_over) else int(np.argmin(cover_ts))
cand_typ = np.where((cover_ts > 0.72) & (cover_ts < 0.82) & (Q_ts >= 30) & (Q_ts <= 45))[0]
si_typ = int(cand_typ[0]) if len(cand_typ) else int(np.argsort(np.abs(cover_ts - 0.77))[0])


def policy_table_for(si, j_prev=0):
    Q = int(Q_ts[si])
    _, pol = dp.solve_dp(alpha_em_test[si], Q, em["beta"], gamma_em, em["k"],
                         float(meta["dgp"]["unit_cost_frac"]), float(meta["dgp"]["salvage_frac"]))
    return pol[:, :, j_prev], Q


cmap = ListedColormap(["#F4F6F8", "#D9E2EA", "#A9C0D0", "#6E9AA8", "#3F7D8C", ORANGE])
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
norm = BoundaryNorm(bounds, cmap.N)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
for ax, si, j_prev, lab in [(axes[0], si_over, 0, "A. First markdown from full price"),
                            (axes[1], si_over, 2, "B. Continuing once already at 20% off")]:
    pol_t, Q = policy_table_for(si, j_prev)
    im = ax.imshow(pol_t.T, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                   extent=[0.5, 12.5, -0.5, Q + 0.5])
    ax.set_xlabel("Week of season"); ax.set_ylabel("Units remaining in stock")
    ax.set_title(lab, fontsize=9.0, loc="left")
    ax.set_xticks(range(1, 13))
    ax.grid(False)
fig.suptitle(f"Optimal markdown map for an over-stocked style (Q = {int(Q_ts[si_over])}, "
             f"full-price cover {cover_ts[si_over]:.2f})", fontsize=9.6, fontweight="bold", y=1.02)
cb = fig.colorbar(im, ax=axes, ticks=[0, 1, 2, 3, 4, 5], fraction=0.025, pad=0.02)
cb.ax.set_yticklabels(["0%", "10%", "20%", "30%", "40%", "50%"])
cb.set_label("Recommended discount", fontsize=8)
cb.outline.set_visible(False)
save(fig, "fig06_dp_policy_maps.png")
policy_styles = {"style_over": int(ts.loc[si_over, "style_id"]), "style_typ": int(ts.loc[si_typ, "style_id"]),
                 "over_Q": int(Q_ts[si_over]), "over_cover": float(cover_ts[si_over]),
                 "over_alpha_em": float(alpha_em_test[si_over])}

# ============================================================ Fig 7: policy comparison
ps = pd.read_csv(OUT / "policy_summary.csv")
order = ["Myopic", "Fixed 30% at wk 6", "Fixed 20% at wk 4", "Historical heuristic",
         "No markdown", "Tuned two-step", "Cover rule", "DP - naive", "DP - EM", "DP - oracle"]
ps = ps.set_index("policy").loc[order].reset_index()
cols = []
for p in ps["policy"]:
    if p == "DP - EM": cols.append(ORANGE)
    elif p == "DP - oracle": cols.append(NAVY)
    elif p == "DP - naive": cols.append(GOLD)
    elif p in ("Tuned two-step", "No markdown", "Fixed 30% at wk 6", "Fixed 20% at wk 4"): cols.append(GREY)
    elif p == "Cover rule": cols.append(TEAL)
    else: cols.append("#C7CFD8")
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axes[0]
ys = np.arange(len(ps))[::-1]
sev = []
for i, r in ps.iterrows():
    sev.append(1.96 * r["margin_mean"] * 0 if False else 0)
ax.barh(ys, ps["margin_mean"] / 1000, color=cols, height=0.68)
for yv, r in zip(ys, ps.itertuples()):
    lift = r.margin_lift_vs_tuned_pct
    txt = f"₹{r.margin_mean/1000:,.0f}k"
    if r.policy in ("DP - EM", "DP - oracle", "DP - naive"):
        txt += f"  ({lift:+.1f}%)"
    ax.text(r.margin_mean / 1000 + 4, yv, txt, va="center", fontsize=7.2,
            color=NAVY if "DP" in r.policy else DIM,
            fontweight="bold" if r.policy in ("DP - EM", "DP - oracle") else "normal")
ax.set_yticks(ys); ax.set_yticklabels(ps["policy"], fontsize=7.8)
ax.set_xlabel("Mean gross margin per style (₹ thousands)")
ax.set_xlim(0, ps["margin_mean"].max() / 1000 * 1.34)
ax.set_title("A. Test-season gross margin", loc="left")
ax.grid(axis="y", visible=False)
ax = axes[1]
for r in ps.itertuples():
    col = ORANGE if r.policy == "DP - EM" else NAVY if r.policy == "DP - oracle" else GOLD if r.policy == "DP - naive" else GREY if "Fixed" in r.policy or r.policy in ("Tuned two-step", "No markdown") else TEAL
    ax.scatter(r.avg_price * 100, r.margin_mean / 1000, s=30 + 90 * r.sellthrough, color=col,
               alpha=0.9, edgecolor="white", linewidth=0.8, zorder=3)
callouts = {  # policy: (text x, text y, ha)
    "DP - oracle": (91.0, 560.0, "left"),
    "DP - EM": (62.0, 551.0, "left"),
    "Cover rule": (64.0, 532.0, "left"),
    "Tuned two-step": (96.0, 526.0, "left"),
    "No markdown": (99.0, 494.0, "left"),
    "Historical heuristic": (70.0, 468.0, "left"),
    "Myopic": (56.0, 300.0, "left"),
}
for r in ps.itertuples():
    if r.policy in callouts:
        tx, ty, ha = callouts[r.policy]
        ax.annotate(r.policy, xy=(r.avg_price * 100, r.margin_mean / 1000), xytext=(tx, ty),
                    textcoords="data", fontsize=6.9, ha=ha, va="center",
                    color=NAVY if "DP" in r.policy else DIM,
                    fontweight="bold" if "DP" in r.policy else "normal",
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7, shrinkA=1, shrinkB=3))
ax.set_xlabel("Average selling price (% of full price)")
ax.set_ylabel("Mean gross margin (₹ thousands)")
ax.set_title("B. Margin vs price realised (bubble = sell-through)", loc="left")
ax.set_xlim(45, 116); ax.set_ylim(255, 580)
fig.tight_layout(w_pad=2.2)
save(fig, "fig07_policy_comparison.png")

# ============================================================ Fig 8: per-style lift
pbs = pd.read_csv(OUT / "policy_by_style.csv")
em_s = pbs[pbs["policy"] == "DP - EM"].set_index("style_id")
tu_s = pbs[pbs["policy"] == "Tuned two-step"].set_index("style_id")
lift = (em_s["margin"] - tu_s["margin"]) / 1000.0
lift_pct = 100 * (em_s["margin"] / tu_s["margin"] - 1)
fig, ax = plt.subplots(figsize=(7.4, 2.7))
xs = np.sort(lift_pct.to_numpy()); ys = np.arange(1, len(xs) + 1) / len(xs) * 100
ax.plot(xs, ys, color=ORANGE, lw=2.0)
ax.axvline(0, color=NAVY, ls="--", lw=1.1)
share_pos = float((lift.values > 0).mean() * 100)
ax.axhline(share_pos, color=GREY, ls=":", lw=0.9)
ax.set_xlabel("Per-style margin change of DP (EM) vs tuned fixed calendar (%)")
ax.set_ylabel("% of held-out styles")
ax.set_title("DP with EM parameters beats the tuned fixed calendar on most styles")
ax.set_xlim(-25, 45); ax.set_ylim(0, 102)
ax.annotate(f"{share_pos:.1f}% of styles improve\nmedian lift {np.median(lift_pct):+.1f}%",
            xy=(0, share_pos), xytext=(-22, 78), fontsize=8, color=NAVY, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0))
ax.fill_betweenx(ys, 0, xs, where=xs > 0, color=ORANGE, alpha=0.10)
ax.fill_betweenx(ys, 0, xs, where=xs <= 0, color=GREY, alpha=0.12)
fig.tight_layout()
save(fig, "fig08_per_style_lift.png")
lift_stats = {"share_improved_pct": share_pos, "median_lift_pct": float(np.median(lift_pct)),
              "mean_lift_pct": float(np.mean(lift_pct)), "p10_lift_pct": float(np.percentile(lift_pct, 10)),
              "p90_lift_pct": float(np.percentile(lift_pct, 90)), "median_lift_inr": float(np.median(lift) * 1000)}

# ============================================================ Fig 9: robustness
rb = pd.read_csv(OUT / "robustness_elasticity.csv")
rs = pd.read_csv(OUT / "robustness_salvage.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
ax = axes[0]
pols = ["Tuned two-step", "DP - naive", "DP - EM"]
xpos = np.arange(3); width = 0.26
betas = [-2.25, -1.80, -1.35]
cols_p = {"Tuned two-step": GREY, "DP - naive": GOLD, "DP - EM": ORANGE}
for i, p in enumerate(pols):
    vals = [rb[(rb.policy == p) & (rb.beta_true == b)]["regret_vs_oracle_pct"].iloc[0] for b in betas]
    ax.bar(xpos + (i - 1) * width, vals, width=width, color=cols_p[p], label=p)
    for xv, v in zip(xpos + (i - 1) * width, vals):
        ax.text(xv, v + 0.15, f"{v:.1f}", ha="center", fontsize=6.5, color=DIM)
ax.set_xticks(xpos); ax.set_xticklabels(["−2.25\n(more elastic)", "−1.80", "−1.35\n(less elastic)"])
ax.set_xlabel("True elasticity in the test season")
ax.set_ylabel("Regret vs oracle DP (%)")
ax.set_title("A. Robustness to elasticity misspecification", loc="left")
ax.set_ylim(0, 8.0)
ax.legend(fontsize=6.8, loc="upper right")
ax = axes[1]
for i, p in enumerate(["No markdown", "Tuned two-step", "DP - EM", "DP - oracle"]):
    vals = [rs[(rs.policy == p) & (rs.salvage_frac == s)]["margin_mean"].iloc[0] / 1000 for s in (0.0, 0.10, 0.25)]
    col = {"No markdown": "#C7CFD8", "Tuned two-step": GREY, "DP - EM": ORANGE, "DP - oracle": NAVY}[p]
    ax.bar(xpos + (i - 1.5) * 0.2, vals, width=0.2, color=col, label=p)
ax.set_xticks(xpos); ax.set_xticklabels(["0%", "10%", "25%"])
ax.set_xlabel("End-of-season salvage value (% of full price)")
ax.set_ylabel("Mean gross margin (₹ thousands)")
ax.set_title("B. Salvage value changes how deep to cut", loc="left")
ax.set_ylim(0, 730)
ax.legend(fontsize=6.3, loc="upper center", ncol=4, columnspacing=0.8, handlelength=1.2)
fig.tight_layout(w_pad=2.0)
save(fig, "fig09_robustness.png")

# ============================================================ Fig 10: DL benchmark
dl = pd.read_csv(OUT / "dl_benchmark.csv")
dlr = json.load(open(OUT / "dl_results.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axes[0]
order_dl = ["Oracle (true DGP)", "Neural net (embeddings)", "NB - naive", "NB - EM (censored)"]
names = {"Oracle (true DGP)": "Oracle (true DGP)", "Neural net (embeddings)": "Neural net\n(early-stopped)",
         "NB - naive": "NB naive\n(no censoring fix)", "NB - EM (censored)": "NB EM\n(censored)"}
cols_dl = {"Oracle (true DGP)": NAVY, "Neural net (embeddings)": TEAL, "NB - naive": GOLD, "NB - EM (censored)": ORANGE}
ys = np.arange(len(order_dl))
for yv, m in zip(ys, order_dl):
    r = dl[dl.model == m].iloc[0]
    ax.barh(yv, -r.mean_loglik, color=cols_dl[m], height=0.62)
    ax.errorbar(-r.mean_loglik, yv, xerr=1.96 * r.se_loglik, fmt="none", ecolor=NAVY, elinewidth=1.0, capsize=3)
    ax.text(0.05, yv, f"{r.mean_loglik:.2f}", va="center", fontsize=7.8, color="white", fontweight="bold")
    ax.text(1.22, yv, f"implied β = {r.implied_elasticity:.2f}", va="center", fontsize=6.7, color="white", fontweight="bold")
ax.set_yticks(ys); ax.set_yticklabels([names[m] for m in order_dl], fontsize=7.5)
ax.set_xlabel("Held-out mean negative log-likelihood (lower is better)")
ax.set_title("A. Held-out Season B predictive fit", loc="left")
ax.set_xlim(0, 2.72)
ax.grid(axis="y", visible=False)
ax = axes[1]
trace = np.array(dlr["train_loss_trace"])
ep_tr = np.arange(len(trace)) * 50
ax.plot(ep_tr, trace, color=ORANGE, lw=1.7, label="Training loss")
vt = np.array(dlr["val_trace"])
ax.plot(vt[:, 0], vt[:, 1], color=NAVY, lw=1.5, label="Validation loss")
ax.axvline(dlr["best_epoch"], color=GREY, ls="--", lw=1.1)
ax.text(dlr["best_epoch"] + 12, max(trace.max(), vt[:, 1].max()) * 0.94,
        f"early stop\n(epoch {dlr['best_epoch']})", fontsize=7, color=NAVY)
ax.set_xlabel("Epoch"); ax.set_ylabel("Censored NB loss")
ax.set_title("B. Validation loss rises as capacity overfits", loc="left")
ax.legend(fontsize=7, loc="center right")
fig.tight_layout(w_pad=2.0)
save(fig, "fig10_dl_benchmark.png")

# ============================================================ Fig 11: week effects & alpha recovery
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
ax = axes[0]
wks = np.arange(1, 13)
ax.plot(wks, gamma_true, color=NAVY, lw=2.6, label="True", marker="o", ms=3.5)
ax.plot(wks, gamma_em, color=ORANGE, lw=1.5, ls="--", marker="s", ms=3, label="EM estimate")
ax.plot(wks, gamma_naive, color=TEAL, lw=1.5, ls=":", marker="^", ms=3, label="Naive NB estimate")
ax.set_xlabel("Week of season"); ax.set_ylabel("Week effect on log demand")
ax.set_title("A. Seasonality recovery (EM)")
ax.legend(fontsize=7)
ax.set_xticks(range(1, 13))
ax = axes[1]
ax.scatter(alpha_true_test, alpha_em_test, s=10, color=ORANGE, alpha=0.65, label="EM (censored)")
ax.scatter(alpha_true_test, alpha_naive_test, s=8, color=TEAL, alpha=0.35, label="Naive NB")
lims = [min(alpha_true_test.min(), alpha_em_test.min()) - 0.1, max(alpha_true_test.max(), alpha_em_test.max()) + 0.1]
ax.plot(lims, lims, color=NAVY, ls="--", lw=1.1)
ax.set_xlabel("True style demand level  α"); ax.set_ylabel("Estimated  α")
ax.set_title("B. Style-level demand on held-out styles")
ax.legend(fontsize=7)
fig.tight_layout(w_pad=2.0)
save(fig, "fig11_gamma_alpha.png")

# save extra derived stats
extra = {"policy_styles": policy_styles, "lift_stats": lift_stats,
         "recovery": recovery}
with open(OUT / "figure_stats.json", "w") as f:
    json.dump(extra, f, indent=2, default=float)
print("done")
