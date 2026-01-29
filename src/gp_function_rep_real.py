#!/usr/bin/env python3
# ============================================================
# GP-Kmix (MAP) — Nyström — DADOS REAIS (bancos completos)
#
# Principais:
#   (1) X: min–max por coluna (fit no treino, aplica no teste) -> [0,1]
#   (2) X: centralização X <- X - 0.5
#   (3) y: padronização no treino (z-score) para treinar; despadroniza previsões
#   (4) split: escolhe subamostra de tamanho n_total do dataset e separa test_frac (padrão 10%)
#   (5) treino MAP com Nyström (posto N), âncoras first ou kmeans
#
# Saída:
#   - JSON com métricas na escala original + parâmetros MAP + tempos + detalhes de split/preprocess
# Requisitos:
#   pip install numpy torch scikit-learn pandas ucimlrepo
# Datasets suportados:
#   - superconduct (OpenML id=44148)
#   - yearpredictionmsd (OpenML id=4352)
#
# Observação:
#   * O alvo do YearPredictionMSD é numérico (ano). É tratado como regressão.
# ============================================================

import argparse
import time
import math
import os
import json
from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from sklearn.datasets import fetch_openml

# ------------------ Config torch ------------------
torch.set_default_dtype(torch.float32)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    os.environ.setdefault("OMP_NUM_THREADS", str(torch.get_num_threads()))
    os.environ.setdefault("MKL_NUM_THREADS", str(torch.get_num_threads()))

print(f"[INFO] device={device} | torch_num_threads={torch.get_num_threads()}")

# ------------------ Utils numéricos ------------------
def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def softplus_inv(y: torch.Tensor | float) -> torch.Tensor:
    if not torch.is_tensor(y):
        y = torch.tensor(float(y))
    y = y.clamp_min(1e-12)
    return torch.log(torch.expm1(y))

def cholesky_stable(K: torch.Tensor, jitter=1e-6, max_tries=9, grow=10.0):
    """Cholesky com jitter adaptativo; tenta algumas vezes antes de shift por autovalor mínimo."""
    K = 0.5 * (K + K.T)
    I = torch.eye(K.size(0), dtype=K.dtype, device=K.device)
    j = float(jitter)
    for _ in range(max_tries):
        try:
            L = torch.linalg.cholesky(K + j * I)
            return L, j
        except RuntimeError:
            j *= grow
    eigvals = torch.linalg.eigvalsh(K)
    shift = (-eigvals.min().item() + 1e-8) if eigvals.min().item() < 0 else 0.0
    L = torch.linalg.cholesky(K + (j + shift) * I)
    return L, j + shift

# ------------------ Kernel misto (igual ao seu) ------------------
class GPParams(nn.Module):
    def __init__(self):
        super().__init__()
        init1 = softplus_inv(1.0).detach().clone()
        init_eps = softplus_inv(1e-2).detach().clone()

        self.raw_sigma_b = nn.Parameter(init1.clone())
        self.raw_sigma_v = nn.Parameter(init1.clone())
        self.raw_sigma_u = nn.Parameter(init1.clone())
        self.raw_sigma_a = nn.Parameter(init1.clone())

        self.raw_alpha  = nn.Parameter(torch.tensor(0.0))
        self.raw_weight = nn.Parameter(torch.tensor(0.0))

        # sigma_eps é dp do ruído na escala DO TREINO (aqui: y padronizado)
        self.raw_sigma_eps = nn.Parameter(init_eps.clone())

    @property
    def sigma_b(self): return F.softplus(self.raw_sigma_b) + 1e-12
    @property
    def sigma_v(self): return F.softplus(self.raw_sigma_v) + 1e-12
    @property
    def sigma_u(self): return F.softplus(self.raw_sigma_u) + 1e-12
    @property
    def sigma_a(self): return F.softplus(self.raw_sigma_a) + 1e-12

    @property
    def alpha(self): return torch.sigmoid(self.raw_alpha).clamp(1e-6, 1-1e-6)
    @property
    def w(self):     return torch.sigmoid(self.raw_weight).clamp(1e-6, 1-1e-6)

    @property
    def sigma_eps(self):  # dp>0
        return F.softplus(self.raw_sigma_eps) + 1e-12

class MixtureNeuralKernel(nn.Module):
    def __init__(self, gp: GPParams):
        super().__init__()
        self.gp = gp

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        p = self.gp
        sb, sv, su, sa, a, w = p.sigma_b, p.sigma_v, p.sigma_u, p.sigma_a, p.alpha, p.w

        sq1 = (x1**2).sum(dim=1, keepdim=True)
        sq2 = (x2**2).sum(dim=1, keepdim=True)
        z1  = torch.sqrt(su**2 * sq1 + sa**2 + 1e-12)
        z2  = torch.sqrt(su**2 * sq2 + sa**2 + 1e-12)

        cov   = su**2 * (x1 @ x2.T) + sa**2
        denom = (z1 @ z2.T).clamp_min(1e-12)
        rho   = (cov / denom).clamp(-1 + 5e-6, 1 - 5e-6)
        theta = torch.acos(rho)

        # k_s (arcsin)
        a1 = 1.0 + 0.5 * math.pi * (z1**2)
        a2 = 1.0 + 0.5 * math.pi * (z2**2)
        denom_as = torch.sqrt((a1 @ a2.T).clamp_min(1e-12))
        arg = (((0.5 * math.pi) * cov / denom_as)).clamp(-1 + 5e-6, 1 - 5e-6)
        k_s = (2.0 / math.pi) * torch.arcsin(arg)

        # k_a (leaky-like)
        relu_like = torch.sqrt((1 - rho**2).clamp_min(0.0)) + rho * (math.pi - theta)
        zprod = z1 @ z2.T
        k_a = a * rho * zprod + ((1 - a)**2) * (zprod / (2.0 * math.pi)) * relu_like

        K = sb**2 + sv**2 * (w * k_s + (1 - w) * k_a)
        if x1.data_ptr() == x2.data_ptr() and x1.shape[0] == x2.shape[0]:
            K = 0.5 * (K + K.T)
        return K

# ------------------ Âncoras (kmeans leve estilo kmeans++ + Lloyd) ------------------
def select_kmeans_anchors(X: torch.Tensor, N: int, iters: int = 8, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    n = X.shape[0]
    if N > n:
        raise ValueError(f"N={N} > n={n}")

    first = torch.randint(0, n, (1,), device=X.device).item()
    centers = [first]
    min_d2 = torch.cdist(X[first:first+1], X).pow(2).view(-1)

    for _ in range(1, N):
        probs = (min_d2 / (min_d2.sum() + 1e-12)).clamp_min(1e-12)
        nxt = torch.multinomial(probs, 1).item()
        centers.append(nxt)
        d2_new = torch.cdist(X[nxt:nxt+1], X).pow(2).view(-1)
        min_d2 = torch.minimum(min_d2, d2_new)

    C = X[torch.tensor(centers, device=X.device)]
    for _ in range(max(0, iters)):
        D = torch.cdist(X, C)
        assign = torch.argmin(D, dim=1)
        newC = torch.zeros_like(C)
        for k in range(N):
            mask = (assign == k)
            newC[k] = X[mask].mean(dim=0) if mask.any() else X[torch.randint(0, n, (1,), device=X.device)]
        if torch.allclose(newC, C, atol=1e-6):
            break
        C = newC

    # mapeia cada centro para um ponto distinto do dataset (sem repetição)
    idx = torch.empty(N, dtype=torch.long, device=X.device)
    used = set()
    for k in range(N):
        d2 = torch.cdist(C[k:k+1], X).view(-1)
        order = torch.argsort(d2)
        for j in order.tolist():
            if j not in used:
                idx[k] = j
                used.add(j)
                break
    return idx

# ------------------ Métricas ------------------
@torch.no_grad()
def compute_metrics_all(mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    y = y.view(-1)
    mu = mu.view(-1)
    var = var.view(-1).clamp_min(1e-12)
    err = mu - y
    mae = err.abs().mean().item()
    mse = (err**2).mean().item()
    rmse = torch.sqrt((err**2).mean()).item()
    ese = (var + err**2)
    mese = ese.mean().item()
    sdese = ese.std(unbiased=True).item() if ese.numel() > 1 else 0.0
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MESE": mese, "SDESE": sdese}

# ------------------ Prior fraco (na escala padronizada) ------------------
def weak_log_prior(gp: GPParams) -> torch.Tensor:
    eps = 1e-12
    prior = torch.zeros((), device=device)

    # escalas >0
    for s in [gp.sigma_b, gp.sigma_v, gp.sigma_u, gp.sigma_a]:
        prior += -(2.1 + 1.0) * torch.log(s.clamp_min(eps)) - (1.0 / s.clamp_min(eps))

    # beta(1.5,1.5) aproximada
    a = gp.alpha.clamp(eps, 1-eps)
    w = gp.w.clamp(eps, 1-eps)
    prior += (1.5 - 1.0) * torch.log(a) + (1.5 - 1.0) * torch.log(1-a)
    prior += (1.5 - 1.0) * torch.log(w) + (1.5 - 1.0) * torch.log(1-w)

    # nugget na escala z (sd~1): prior leve em tau^2
    tau2 = (gp.sigma_eps**2).clamp_min(eps)
    beta_eps = max(1e-6, (2.5 - 1.0) * (0.02 + 1e-12))
    prior += -(2.5 + 1.0) * torch.log(tau2) - (beta_eps / tau2)
    return prior

# ------------------ Âncora: treino/pred ------------------
def prep_anchor_train(kernel: MixtureNeuralKernel, XN: torch.Tensor, yN: torch.Tensor, tau2: torch.Tensor):
    KNN = kernel(XN, XN) + tau2 * torch.eye(XN.size(0), device=XN.device, dtype=XN.dtype)
    L, _ = cholesky_stable(KNN, jitter=1e-6)
    alpha = torch.cholesky_solve(yN.view(-1, 1), L)
    return L, alpha

@torch.no_grad()
def prep_anchor_pred(kernel: MixtureNeuralKernel, XN: torch.Tensor, yN: torch.Tensor, tau2: torch.Tensor):
    KNN = kernel(XN, XN) + tau2 * torch.eye(XN.size(0), device=XN.device, dtype=XN.dtype)
    L, _ = cholesky_stable(KNN, jitter=1e-6)
    alpha = torch.cholesky_solve(yN.view(-1, 1), L)
    return L, alpha

@torch.no_grad()
def predict_nystrom(kernel: MixtureNeuralKernel,
                    X_test: torch.Tensor,
                    XN: torch.Tensor,
                    L_N: torch.Tensor,
                    alpha_N: torch.Tensor,
                    tau2: torch.Tensor,
                    batch_size: int = 256):
    mus, vars_ = [], []
    for s in range(0, X_test.size(0), batch_size):
        Xe = X_test[s:s+batch_size]
        K_sN = kernel(Xe, XN)
        K_ss = torch.diagonal(kernel(Xe, Xe))
        mu = (K_sN @ alpha_N).view(-1)
        v = torch.cholesky_solve(K_sN.T, L_N)
        var = (K_ss - torch.sum(K_sN * v.T, dim=1)).clamp_min(1e-12) + tau2
        mus.append(mu)
        vars_.append(var)
    return torch.cat(mus), torch.cat(vars_)

# ------------------ Treino MAP (Nyström) ------------------
def train_map_nystrom(X_train: torch.Tensor,
                      y_train: torch.Tensor,
                      XN: torch.Tensor,
                      yN: torch.Tensor,
                      gp: GPParams,
                      epochs: int,
                      batch_rest: int,
                      lr: float,
                      lr_eps: float,
                      seed_batch: int,
                      prior_on: int = 1) -> Tuple[float, float]:
    kernel = MixtureNeuralKernel(gp)

    params_main, params_eps = [], []
    for name, p in gp.named_parameters():
        if not p.requires_grad:
            continue
        if name == "raw_sigma_eps":
            params_eps.append(p)
        else:
            params_main.append(p)

    if lr_eps is None or lr_eps <= 0:
        opt = Adam(params_main, lr=lr)
        lr_eps_show = 0.0
    else:
        opt = Adam(
            [{"params": params_main, "lr": lr},
             {"params": params_eps,  "lr": lr_eps}]
        )
        lr_eps_show = lr_eps

    rng = torch.Generator(device=X_train.device)
    rng.manual_seed(seed_batch)

    n_train = X_train.size(0)
    N = XN.size(0)
    var_floor = 1e-6  # y padronizado

    t0 = time.perf_counter()
    last = 0.0

    for ep in range(epochs):
        opt.zero_grad()

        tau2 = gp.sigma_eps.pow(2)
        L_N, alpha_N = prep_anchor_train(kernel, XN, yN, tau2=tau2)

        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L_N)))
        constN = yN.new_tensor(2.0 * math.pi).log() * N
        nll_N = 0.5 * (yN @ alpha_N.view(-1) + logdet + constN)

        if n_train > N:
            pool = torch.arange(N, n_train, device=X_train.device)
            sel = torch.randint(
                0, pool.numel(),
                (min(batch_rest, pool.numel()),),
                generator=rng, device=X_train.device
            )
            idx_b = pool[sel]
            Xb = X_train[idx_b]
            yb = y_train[idx_b]

            K_bN = kernel(Xb, XN)
            K_bb = torch.diagonal(kernel(Xb, Xb))
            mu_b = (K_bN @ alpha_N).view(-1)
            v = torch.cholesky_solve(K_bN.T, L_N)
            var_b = (K_bb - torch.sum(K_bN * v.T, dim=1)).clamp_min(1e-12) + tau2

            const = yb.new_tensor(2.0 * math.pi).log()
            v_use = var_b.clamp_min(var_floor)
            terms = 0.5 * ((yb - mu_b)**2 / v_use + torch.log(v_use) + const)
            nll_rest = ((n_train - N) / mu_b.numel()) * torch.sum(terms)
        else:
            nll_rest = torch.tensor(0.0, device=X_train.device)

        prior_term = -weak_log_prior(gp) if prior_on else torch.tensor(0.0, device=X_train.device)

        base_nll = nll_N + nll_rest
        loss = base_nll - prior_term
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gp.parameters(), 5.0)
        opt.step()

        last = float(loss.detach().cpu())
        if (ep % 10 == 0) or (ep == epochs - 1):
            print(
                f"[nystrom] ep {ep+1}/{epochs} | NLL={base_nll.detach().item():.3f} | "
                f"prior={prior_term.detach().item():.3f} | loss={last:.3f} | "
                f"sigma_eps(z)={gp.sigma_eps.detach().item():.6g} | lr={lr:g} lr_eps={lr_eps_show:g}"
            )

    return (time.perf_counter() - t0), last

# ------------------ Preprocess: min–max ------------------
def minmax_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x_min = np.nanmin(X, axis=0)
    x_max = np.nanmax(X, axis=0)
    denom = (x_max - x_min)
    denom[denom == 0] = 1.0
    return x_min, denom

def minmax_apply(X: np.ndarray, x_min: np.ndarray, denom: np.ndarray) -> np.ndarray:
    return (X - x_min) / denom

# ------------------ Datasets (OpenML) ------------------
def load_dataset_real(name: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    name = name.lower().strip()

    if name in ["superconduct", "superconductivity"]:
        ds = fetch_openml(data_id=44148, as_frame=False)
        X = np.asarray(ds.data, dtype=np.float32)
        y = np.asarray(ds.target, dtype=np.float32).reshape(-1)
        meta = {"source": "openml", "data_id": 44148, "name": "superconduct"}
        return X, y, meta

    if name in ["year", "yearpredictionmsd", "year_prediction_msd"]:
        # OpenML tem versões/IDs diferentes circulando; 44027 é o "year" usado em benchmarks recentes
        last_err = None
        for did in [44027, 4352]:
            try:
                ds = fetch_openml(data_id=did, as_frame=False)
                X = np.asarray(ds.data, dtype=np.float32)
                y = np.asarray(ds.target, dtype=np.float32).reshape(-1)
                meta = {"source": "openml", "data_id": did, "name": "YearPredictionMSD"}
                return X, y, meta
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Falha ao carregar YearPredictionMSD via OpenML (tentei 44027 e 4352). Erro: {last_err}")

    raise ValueError(f"Dataset desconhecido: {name}. Use: superconduct | yearpredictionmsd")

# ------------------ Main ------------------
def main():
    ap = argparse.ArgumentParser(description="GP-Kmix MAP via Nyström — DADOS REAIS (bancos completos).")

    ap.add_argument("--dataset", type=str, required=True, help="superconduct | yearpredictionmsd")

    # Cenário: usa uma subamostra de tamanho n_total e faz split interno por test_frac
    ap.add_argument("--n_total", type=int, required=True, help="tamanho total usado no cenário (subamostra do dataset)")
    ap.add_argument("--test_frac", type=float, default=0.10, help="fração do cenário usada como teste (ex.: 0.10)")
    ap.add_argument("--seed_split", type=int, default=0, help="seed p/ subamostra + split")

    # Nyström / treino
    ap.add_argument("--N", type=int, default=500, help="posto (número de âncoras)")
    ap.add_argument("--anchors", choices=["first", "kmeans"], default="kmeans")
    ap.add_argument("--kmeans_iters", type=int, default=8)

    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_rest", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_eps", type=float, default=1e-3)
    ap.add_argument("--prior_on", type=int, default=1)

    # nugget init (na escala padronizada)
    ap.add_argument("--sigma_eps_init", choices=["default", "value"], default="default")
    ap.add_argument("--sigma_eps_value", type=float, default=None)

    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    seed_everything(args.seed_split)

    # -------- load dataset --------
    X, y, meta = load_dataset_real(args.dataset)
    n_total_ds, d_full = X.shape

    if args.n_total > n_total_ds:
        raise ValueError(f"n_total(cenário)={args.n_total} > n_total(dataset)={n_total_ds}")

    # -------- subamostra + split --------
    perm = np.random.permutation(n_total_ds)
    idx_all = perm[:args.n_total]

    n_test = int(round(args.test_frac * args.n_total))
    n_test = max(1, n_test)
    n_train = args.n_total - n_test
    if n_train <= args.N:
        raise ValueError(f"n_train={n_train} precisa ser > N={args.N}. Aumente n_total ou reduza N.")

    idx_tr = idx_all[:n_train]
    idx_te = idx_all[n_train:]

    X_tr_raw = X[idx_tr]
    y_tr_raw = y[idx_tr]
    X_te_raw = X[idx_te]
    y_te_raw = y[idx_te]

    # -------- X: min–max (fit train) -> [0,1] --------
    x_min, denom = minmax_fit(X_tr_raw)
    X_tr = minmax_apply(X_tr_raw, x_min, denom).astype(np.float32)
    X_te = minmax_apply(X_te_raw, x_min, denom).astype(np.float32)

    # -------- X: centraliza --------
    X_tr = X_tr - 0.5
    X_te = X_te - 0.5

    # -------- y: padroniza no treino --------
    y_mean = float(y_tr_raw.mean())
    y_std = float(y_tr_raw.std(ddof=0)) if y_tr_raw.size > 1 else 1.0
    y_std = max(1e-12, y_std)

    y_tr_z = (y_tr_raw - y_mean) / y_std

    # -------- torch tensors --------
    X_train = torch.tensor(X_tr, device=device)
    y_train = torch.tensor(y_tr_z, device=device)
    X_test = torch.tensor(X_te, device=device)
    y_test = torch.tensor(y_te_raw, device=device)

    # -------- anchors --------
    if args.anchors == "kmeans":
        idxN = select_kmeans_anchors(X_train, N=args.N, iters=args.kmeans_iters, seed=args.seed_split)
    else:
        idxN = torch.arange(args.N, device=device)

    XN = X_train[idxN]
    yN = y_train[idxN]

    # -------- init modelo --------
    gp = GPParams().to(device)

    # nugget init: na escala z (sd~1)
    if args.sigma_eps_init == "value":
        if args.sigma_eps_value is None:
            raise ValueError("--sigma_eps_value é obrigatório quando sigma_eps_init=value")
        sigma0 = float(args.sigma_eps_value)
        src0 = "value"
    else:
        sigma0 = 0.02
        src0 = "default(0.02 no z-score)"

    with torch.no_grad():
        gp.raw_sigma_eps.copy_(softplus_inv(sigma0).detach())

    print("\n===== DIAGNÓSTICO (REAL) =====")
    print(f"dataset={args.dataset} | dataset_n={n_total_ds} | d_full={d_full}")
    print(f"scenario_n_total={args.n_total} | n_train={n_train} | n_test={n_test} | test_frac={args.test_frac}")
    print(f"N={args.N} | anchors={args.anchors} | epochs={args.epochs} | batch_rest={args.batch_rest}")
    print(f"y_mean(train)={y_mean:.6f} | y_std(train)={y_std:.6f} | sigma_eps0(z)={sigma0:.6f} (src={src0})")

    # -------- treino --------
    print("\n== Treino MAP (Nyström) ==")
    t_train, last_loss = train_map_nystrom(
        X_train=X_train, y_train=y_train,
        XN=XN, yN=yN,
        gp=gp,
        epochs=args.epochs,
        batch_rest=args.batch_rest,
        lr=args.lr,
        lr_eps=args.lr_eps,
        seed_batch=args.seed_split,
        prior_on=int(args.prior_on),
    )

    # -------- predição --------
    kernel = MixtureNeuralKernel(gp)
    tau2 = gp.sigma_eps.pow(2).detach()

    t0 = time.perf_counter()
    L_N, alpha_N = prep_anchor_pred(kernel, XN, yN, tau2=tau2)
    mu_z, var_z = predict_nystrom(kernel, X_test, XN, L_N, alpha_N, tau2=tau2, batch_size=256)
    t_pred = time.perf_counter() - t0
    t_total = t_train + t_pred

    # despadroniza
    mu = mu_z * y_std + y_mean
    var = var_z * (y_std ** 2)

    mets = compute_metrics_all(mu, var, y_test)

    print("\n===== RESULTADOS (teste) — escala original =====")
    for k in ["MAE", "MSE", "RMSE", "MESE", "SDESE"]:
        print(f"{k:5s} = {mets[k]:.6f}")

    print("\n===== PARÂMETROS MAP =====")
    print(f"sigma_b = {gp.sigma_b.item():.6f}")
    print(f"sigma_v = {gp.sigma_v.item():.6f}")
    print(f"sigma_u = {gp.sigma_u.item():.6f}")
    print(f"sigma_a = {gp.sigma_a.item():.6f}")
    print(f"alpha   = {gp.alpha.item():.6f}")
    print(f"w       = {gp.w.item():.6f}")
    print(f"sigma_eps(z) = {gp.sigma_eps.item():.6f}  (dp no z-score)")
    print(f"sigma_eps(orig) = {(gp.sigma_eps.item()*y_std):.6f}  (dp na escala original)")

    # -------- salvar json --------
    out = {
        "dataset": args.dataset,
        "meta_dataset": meta,
        "dataset_n_total": int(n_total_ds),
        "d_full": int(d_full),
        "scenario": {
            "n_total": int(args.n_total),
            "test_frac": float(args.test_frac),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "seed_split": int(args.seed_split),
        },
        "nystrom": {
            "N": int(args.N),
            "anchors": args.anchors,
            "kmeans_iters": int(args.kmeans_iters),
        },
        "train": {
            "epochs": int(args.epochs),
            "batch_rest": int(args.batch_rest),
            "lr": float(args.lr),
            "lr_eps": float(args.lr_eps if args.lr_eps is not None else 0.0),
            "prior_on": int(args.prior_on),
            "last_loss": float(last_loss),
        },
        "preprocess": {
            "x_minmax": True,
            "x_center": True,
            "y_zscore": True,
            "y_mean_train": float(y_mean),
            "y_std_train": float(y_std),
            "x_min": None,   # opcional: pode salvar, mas é grande
            "x_denom": None, # opcional
        },
        "sigma_eps": {
            "init": args.sigma_eps_init,
            "init_value_z": float(sigma0),
            "dp_z": float(gp.sigma_eps.item()),
            "dp_original": float(gp.sigma_eps.item() * y_std),
            "var_z": float((gp.sigma_eps.item() ** 2)),
            "var_original": float((gp.sigma_eps.item() * y_std) ** 2),
        },
        "times": {
            "train_s": float(t_train),
            "pred_s": float(t_pred),
            "total_s": float(t_total),
        },
        "metrics": mets,
        "params_map": {
            "sigma_b": float(gp.sigma_b.item()),
            "sigma_v": float(gp.sigma_v.item()),
            "sigma_u": float(gp.sigma_u.item()),
            "sigma_a": float(gp.sigma_a.item()),
            "alpha": float(gp.alpha.item()),
            "w": float(gp.w.item()),
        },
    }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Salvo JSON em: {args.out_json}")

if __name__ == "__main__":
    main()
