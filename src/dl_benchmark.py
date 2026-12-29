"""Deep-learning benchmark: neural demand model with style embeddings vs the
structured censored Negative Binomial model.

Trained on the same observed (stock-out-censored) Season A history of the pilot
training styles with a censored NB likelihood.  Unseen test styles receive an
embedding fitted to their own Season A history (all weights frozen).  All models
are scored on held-out Season B latent demand generated under the style's
Season A reference price path.

Run: python src/dl_benchmark.py
"""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import estimation as est

torch.manual_seed(7); np.random.seed(7)
OUT = ROOT / "outputs"; CACHE = ROOT / "cache"


def censored_nb_nll(eta, k, y, cens, max_s=120):
    """Mean censored NB2 negative log-likelihood.

    uncensored: -log f(y);  censored (D >= y): -log P(D >= y), evaluated by
    summing the pmf for d = 0..y-1.
    """
    lam = torch.exp(eta.clamp(-9.0, 9.0))
    kk = k.clamp(min=0.05)
    lp = (torch.lgamma(y + kk) - torch.lgamma(kk) - torch.lgamma(y + 1.0)
          + kk * torch.log(kk / (kk + lam)) + y * torch.log(lam / (kk + lam)))
    nll = -lp
    if cens.any():
        yc = y[cens]; lamc = lam[cens]
        m = int(yc.max().item())
        d = torch.arange(0, m, dtype=lamc.dtype).unsqueeze(0)        # (1, m)
        mask = d < yc.unsqueeze(1)                                  # (n_c, m)
        lp_c = (torch.lgamma(d + kk) - torch.lgamma(kk) - torch.lgamma(d + 1.0)
                + kk * torch.log(kk / (kk + lamc.unsqueeze(1)))
                + d * torch.log(lamc.unsqueeze(1) / (kk + lamc.unsqueeze(1))))
        cdf = (torch.exp(lp_c) * mask).sum(dim=1)
        tail = (1.0 - cdf).clamp(min=1e-12)
        nll_c = -torch.log(tail)
        nll = nll.clone(); nll[cens] = nll_c
    return nll.mean()


class DemandNN(nn.Module):
    def __init__(self, n_styles, emb_dim=4, T=12, hidden=(16, 8)):
        super().__init__()
        self.emb = nn.Embedding(n_styles, emb_dim)
        nn.init.normal_(self.emb.weight, 0.0, 0.05)
        self.fc1 = nn.Linear(emb_dim + 1 + T, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.out = nn.Linear(hidden[1], 1)
        self.log_k = nn.Parameter(torch.tensor(np.log(3.0)))

    def forward(self, s_idx, x, t_idx):
        wk = F.one_hot(t_idx, 12).float()
        h = torch.cat([self.emb(s_idx), x.unsqueeze(1), wk], dim=1)
        h = F.relu(self.fc1(h)); h = F.relu(self.fc2(h))
        eta = self.out(h).squeeze(1)
        k = F.softplus(self.log_k) + 0.05
        return eta, k


def main():
    t0 = time.time()
    with open(CACHE / "data.pkl", "rb") as f:
        C = pickle.load(f)
    data = C["data"]; panel = C["panel_pilot"]
    em = C["em"]; naive = C["naive_nb"]; ts = C["ts"]
    alpha_em = C["alpha_em_test"]; alpha_naive = C["alpha_naive_test"]
    alpha_true = C["alpha_true_test"]; gamma_em = C["gamma_em"]; gamma_naive = C["gamma_naive"]
    gamma_true = C["gamma_true"]; beta_true = float(data["dgp"]["beta_mean"])
    k_true = float(data["dgp"]["k_disp"])

    # tensors for training
    s_tr = torch.tensor(panel.s_idx, dtype=torch.long)
    x_tr = torch.tensor(panel.x, dtype=torch.float32)
    t_tr = torch.tensor(panel.t_idx, dtype=torch.long)
    y_tr = torch.tensor(panel.y, dtype=torch.float32)
    c_tr = torch.tensor(panel.cens.astype(bool))
    # validation split by style for early stopping (every 6th pilot style)
    styles_sorted = np.sort(np.unique(panel.s_idx))
    val_styles = styles_sorted[::6]
    val_mask = np.isin(panel.s_idx, val_styles)
    tr_mask = ~val_mask
    tr_idx = torch.tensor(tr_mask); va_idx = torch.tensor(val_mask)

    model = DemandNN(panel.S, emb_dim=4, hidden=(16, 8))
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-2)
    n_epochs = 600
    losses = []
    val_trace = []
    best_val, best_ep, best_state = np.inf, 0, None
    for ep in range(n_epochs):
        model.train(); opt.zero_grad()
        eta, k = model(s_tr[tr_idx], x_tr[tr_idx], t_tr[tr_idx])
        loss = censored_nb_nll(eta, k, y_tr[tr_idx], c_tr[tr_idx])
        loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if ep % 10 == 0 or ep == n_epochs - 1:
            model.eval()
            with torch.no_grad():
                etav, kv = model(s_tr[va_idx], x_tr[va_idx], t_tr[va_idx])
                vl = float(censored_nb_nll(etav, kv, y_tr[va_idx], c_tr[va_idx]))
            val_trace.append([ep, vl])
            if vl < best_val:
                best_val, best_ep = vl, ep
                best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        if ep % 100 == 0 or ep == n_epochs - 1:
            print(f"  epoch {ep:4d}  train_loss {losses[-1]:.4f}  val_loss {vl:.4f}  k={float(k.detach()):.3f}")
    model.load_state_dict(best_state)
    train_loss = losses[best_ep]
    print(f"  early stopping: best epoch {best_ep}, val loss {best_val:.4f}")

    # ---------------- test-style embeddings (weights frozen) -------------------
    te_in = data["test_A"]; te_in = te_in[te_in["begin_inv"] > 0].reset_index(drop=True)
    te_in = te_in.sort_values(["style_id", "week"]).reset_index(drop=True)
    test_ids = ts["style_id"].to_numpy()
    id_to_pos = {int(s): i for i, s in enumerate(test_ids)}
    s_te = torch.tensor([id_to_pos[int(s)] for s in te_in["style_id"]], dtype=torch.long)
    x_te = torch.tensor(np.log(te_in["price_mult"].to_numpy(float)), dtype=torch.float32)
    t_te = torch.tensor((te_in["week"].to_numpy() - 1).astype(int), dtype=torch.long)
    y_te = torch.tensor(te_in["units_sold"].to_numpy(float), dtype=torch.float32)
    c_te = torch.tensor(te_in["censored"].to_numpy().astype(bool))

    for p in model.parameters():
        p.requires_grad_(False)
    emb = nn.Embedding(len(test_ids), 4)
    nn.init.normal_(emb.weight, 0.0, 0.05)
    opt_e = torch.optim.Adam(emb.parameters(), lr=0.05, weight_decay=1e-3)
    n_emb_steps = 800
    for step in range(n_emb_steps):
        opt_e.zero_grad()

        def forward_test():
            wk = F.one_hot(t_te, 12).float()
            h = torch.cat([emb(s_te), x_te.unsqueeze(1), wk], dim=1)
            h = F.relu(model.fc1(h)); h = F.relu(model.fc2(h))
            eta = model.out(h).squeeze(1)
            k = F.softplus(model.log_k) + 0.05
            return eta, k

        eta_e, k_e = forward_test()
        loss_e = censored_nb_nll(eta_e, k_e, y_te, c_te)
        loss_e.backward(); opt_e.step()
        if step % 200 == 0 or step == n_emb_steps - 1:
            print(f"  emb step {step:4d}  loss {float(loss_e.detach()):.4f}")
    k_nn = float(F.softplus(model.log_k) + 0.05)

    # ---------------- held-out Season B latent demand ---------------------------
    # reference price path = each test style's observed Season A price path
    ref = (data["test_A"].sort_values(["style_id", "week"])
           .groupby("style_id")["price_mult"].apply(list))
    m_ref = np.array([ref[s] for s in test_ids], dtype=float)          # (S, T)
    logm = np.log(m_ref)

    rng = np.random.default_rng(12345)
    R = 20
    lam_true_B = np.exp(alpha_true[:, None] + gamma_true[None, :] + beta_true * logm)
    p_true = k_true / (k_true + lam_true_B)
    D_B = rng.negative_binomial(k_true, p_true[:, :, None], size=(len(test_ids), 12, R)).astype(float)

    preds = {}
    # NB-EM
    lam_em = np.exp(alpha_em[:, None] + gamma_em[None, :] + em["beta"] * logm)
    preds["NB - EM (censored)"] = (lam_em, em["k"], em["beta"])
    # NB-naive
    lam_nv = np.exp(alpha_naive[:, None] + gamma_naive[None, :] + naive["beta"] * logm)
    preds["NB - naive"] = (lam_nv, naive["k"], naive["beta"])
    # NN
    with torch.no_grad():
        eta_all = np.zeros((len(test_ids), 12))
        for t in range(12):
            tt = torch.full((len(test_ids),), t, dtype=torch.long)
            xx = torch.tensor(logm[:, t], dtype=torch.float32)
            ss = torch.arange(len(test_ids), dtype=torch.long)
            wk = F.one_hot(tt, 12).float()
            h = torch.cat([emb(ss), xx.unsqueeze(1), wk], dim=1)
            h = F.relu(model.fc1(h)); h = F.relu(model.fc2(h))
            eta_all[:, t] = model.out(h).squeeze(1).numpy()
    lam_nn = np.exp(eta_all)
    preds["Neural net (embeddings)"] = (lam_nn, k_nn, None)
    # Oracle
    preds["Oracle (true DGP)"] = (lam_true_B, k_true, beta_true)

    # NN implied elasticity via central difference in log price
    def nn_eta(x_val, t):
        wk = torch.zeros(len(x_val), 12); wk[:, t] = 1.0
        h = torch.cat([emb(torch.arange(len(x_val))),
                       torch.tensor(x_val, dtype=torch.float32).unsqueeze(1), wk], dim=1)
        h = F.relu(model.fc1(h)); h = F.relu(model.fc2(h))
        return model.out(h).squeeze(1).detach().numpy()

    eps = 0.05
    elas = []
    for t in range(12):
        e_hi = nn_eta(logm[:, t] + eps, t); e_lo = nn_eta(logm[:, t] - eps, t)
        elas.append((e_hi - e_lo) / (2 * eps))
    implied_elas_nn = float(np.mean(elas))

    rows = []; per_style = {}
    for name, (lam, k, beta_imp) in preds.items():
        ll = est.nb_logpmf(D_B, lam[:, :, None], k)           # (S, T, R)
        ll_style = ll.mean(axis=(1, 2))
        rel_bias = float(np.mean(lam / lam_true_B - 1.0))
        mae = float(np.mean(np.abs(lam - lam_true_B)))
        rows.append({
            "model": name, "mean_loglik": float(ll.mean()),
            "se_loglik": float(ll_style.std(ddof=1) / np.sqrt(len(ll_style))),
            "rel_bias_pct": 100 * rel_bias, "mae_units": mae,
            "k": float(k), "implied_elasticity": (float(beta_imp) if beta_imp is not None else implied_elas_nn),
        })
        per_style[name] = ll_style
    # parameter counts
    n_nn_weights = sum(p.numel() for p in model.parameters()) + emb.weight.numel()
    n_nb_fe = panel.S + 13 + 1   # style intercepts + week effects + beta (+k)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "dl_benchmark.csv", index=False)
    print(out.round(3).to_string(index=False))
    res = {"train_loss_trace": losses[::50], "val_trace": val_trace,
           "best_epoch": int(best_ep), "best_val_loss": float(best_val),
           "train_loss_final": train_loss,
           "k_nn": k_nn, "implied_elasticity_nn": implied_elas_nn,
           "n_params_nn": int(n_nn_weights), "n_params_nb_fe": int(n_nb_fe),
           "rows": rows, "runtime_sec": time.time() - t0}
    with open(OUT / "dl_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    np.save(CACHE / "dl_per_style_ll.npy", np.vstack([per_style[n] for n in preds]))
    with open(CACHE / "dl_per_style_ll_names.json", "w") as f:
        json.dump(list(preds.keys()), f)
    print(f"Done in {time.time()-t0:.1f}s; NN params={n_nn_weights}, NB FE params={n_nb_fe}")


if __name__ == "__main__":
    main()
