# ============================================================
# GP-Kmix (MAP) — Nyström (somente) — REVISADO (com init flexível do nugget)
# Em que:
#  (A) --sigma_eps_init: sd02 | sim_rule | pt | value (com fallback automático)
#  (B) --lr_eps: LR separado para sigma_eps (param groups no Adam)
#  (C) sim_rule usa a diagonal fechada de K_mix(x,x), sem formar matrizes n×n
# Mantém:
#  (1) sigma_eps treinável de verdade (tau2 como Tensor com grad no treino)
#  (2) bloco âncora do treino sem no_grad
# Saída:
#   - JSON com métricas na escala original + parâmetros MAP + tempos + detalhes de split/preprocess
# ============================================================

import argparse, time, math, os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

torch.set_default_dtype(torch.float32)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 8))
    os.environ.setdefault("OMP_NUM_THREADS", str(torch.get_num_threads()))
    os.environ.setdefault("MKL_NUM_THREADS", str(torch.get_num_threads()))

print(f"[INFO] device={device} | torch_num_threads={torch.get_num_threads()}")

# ------------------ Utils ------------------
def softplus_inv(y: torch.Tensor | float) -> torch.Tensor:
    if not torch.is_tensor(y):
        y = torch.tensor(float(y))
    y = y.clamp_min(1e-12)
    return torch.log(torch.expm1(y))

def cholesky_stable(K, jitter=1e-6, max_tries=9, grow=10.0):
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

def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ------------------ Kernel misto ------------------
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
    def sigma_eps(self):  # dp > 0
        return F.softplus(self.raw_sigma_eps) + 1e-12


class MixtureNeuralKernel(nn.Module):
    def __init__(self, gp: GPParams):
        super().__init__()
        self.gp = gp

    def forward(self, x1, x2):
        p = self.gp
        sb, sv, su, sa, a, w = p.sigma_b, p.sigma_v, p.sigma_u, p.sigma_a, p.alpha, p.w

        sq1 = (x1**2).sum(dim=1, keepdim=True)
        sq2 = (x2**2).sum(dim=1, keepdim=True)
        z1  = torch.sqrt(su**2 * sq1 + sa**2 + 1e-12)
        z2  = torch.sqrt(su**2 * sq2 + sa**2 + 1e-12)

        cov   = su**2 * (x1 @ x2.T) + sa**2
        denom = (z1 @ z2.T).clamp_min(1e-12)
        rho   = (cov / denom).clamp(-1+5e-6, 1-5e-6)
        theta = torch.acos(rho)

        # k_s (arcsin)
        a1 = 1.0 + 0.5 * math.pi * (z1**2)
        a2 = 1.0 + 0.5 * math.pi * (z2**2)
        denom_as = torch.sqrt((a1 @ a2.T).clamp_min(1e-12))
        arg = (((0.5 * math.pi) * cov / denom_as)).clamp(-1+5e-6, 1-5e-6)
        k_s = (2.0 / math.pi) * torch.arcsin(arg)

        # k_a (leaky-like)
        relu_like = torch.sqrt((1 - rho**2).clamp_min(0.0)) + rho * (math.pi - theta)
        zprod = z1 @ z2.T
        k_a = a * rho * zprod + ((1 - a)**2) * (zprod / (2.0 * math.pi)) * relu_like

        K = sb**2 + sv**2 * (w * k_s + (1 - w) * k_a)
        if x1.data_ptr() == x2.data_ptr() and x1.shape[0] == x2.shape[0]:
            K = 0.5 * (K + K.T)
        return K

# ------------------ Diagonal fechada de K_mix(x,x) (para sim_rule) ------------------
@torch.no_grad()
def kmix_diag_mean_closed_form(X: torch.Tensor,
                              sigma_b: float, sigma_v: float, sigma_u: float, sigma_a: float,
                              alpha: float, w: float) -> float:
    """
    Computa mean_i K_mix(x_i, x_i) via fórmula fechada (sem matriz n×n).
    Assume o mesmo K_mix do seu kernel.
    """
    # ||x||^2
    sq = (X**2).sum(dim=1)  # [n]
    su2 = float(sigma_u)**2
    sa2 = float(sigma_a)**2
    sb2 = float(sigma_b)**2
    sv2 = float(sigma_v)**2

    # sigma_z^2 = sigma_u^2||x||^2 + sigma_a^2
    sigz2 = su2 * sq + sa2  # [n], tensor float32

    # kappa_suave(sigz2)
    # (2/pi) * arcsin( ( (pi/2)*sigz2 ) / (1 + (pi/2)*sigz2 ) )
    t = (0.5 * math.pi) * sigz2
    frac = t / (1.0 + t)
    frac = frac.clamp(-1+1e-6, 1-1e-6)
    k_s = (2.0 / math.pi) * torch.arcsin(frac)

    # kappa_ang(sigz2) = sigz2 * ( alpha + (1-alpha)^2/2 )
    a = float(alpha)
    k_ang = sigz2 * (a + (1.0 - a)**2 / 2.0)

    w_ = float(w)
    Kdiag = sb2 + sv2 * (w_ * k_s + (1.0 - w_) * k_ang)
    return float(Kdiag.mean().item())

# ------------------ Âncoras ------------------
def select_kmeans_anchors(X, N, iters=8, seed=0):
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
def compute_metrics_all(mu, var, y):
    y = y.view(-1); mu = mu.view(-1); var = var.view(-1).clamp_min(1e-12)
    err = mu - y
    mae  = err.abs().mean().item()
    mse  = (err**2).mean().item()
    rmse = torch.sqrt((err**2).mean()).item()
    ese  = (var + err**2)
    mese = ese.mean().item()
    sdese = ese.std(unbiased=True).item() if ese.numel() > 1 else 0.0
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MESE": mese, "SDESE": sdese}

@torch.no_grad()
def compute_metrics_relative(mu, var, y, eps):
    y = y.view(-1); mu = mu.view(-1); var = var.view(-1).clamp_min(1e-12)
    err = mu - y
    denom = y.abs() + eps
    mae_rel = (err.abs() / denom).mean().item()
    rmse_rel = torch.sqrt(((err / denom)**2).mean()).item()
    ese_rel = (var + err**2) / (denom**2)
    return {
        "MAE_Rel": mae_rel,
        "RMSE_Rel": rmse_rel,
        "MESE_Rel": ese_rel.mean().item(),
        "SDESE_Rel": ese_rel.std(unbiased=True).item() if ese_rel.numel() > 1 else 0.0
    }

# ------------------ Prior fraco ------------------
def weak_log_prior(gp: GPParams, ystd: float):
    eps = 1e-12
    prior = torch.zeros((), device=device)

    for s in [gp.sigma_b, gp.sigma_v, gp.sigma_u, gp.sigma_a]:
        prior += -(2.1 + 1.0) * torch.log(s.clamp_min(eps)) - (1.0 / s.clamp_min(eps))

    a = gp.alpha.clamp(eps, 1-eps)
    w = gp.w.clamp(eps, 1-eps)
    prior += (1.5 - 1.0) * torch.log(a) + (1.5 - 1.0) * torch.log(1-a)
    prior += (1.5 - 1.0) * torch.log(w) + (1.5 - 1.0) * torch.log(1-w)

    tau = gp.sigma_eps
    beta_eps = max(1e-6, (2.5 - 1.0) * (0.02 * ystd + 1e-12))
    prior += -(2.5 + 1.0) * torch.log((tau**2).clamp_min(eps)) - (beta_eps / ((tau**2) + eps))
    return prior

# ------------------ Bloco âncora (TREINO, com grad) ------------------
def prep_anchor_train(kernel, XN, yN, tau2):
    KNN = kernel(XN, XN)
    if tau2 is not None:
        KNN = KNN + tau2 * torch.eye(XN.size(0), device=XN.device, dtype=XN.dtype)
    L, _ = cholesky_stable(KNN, jitter=1e-6)
    alpha = torch.cholesky_solve(yN.view(-1,1), L)
    return L, alpha

# ------------------ Bloco âncora (PREDIÇÃO, sem grad) ------------------
@torch.no_grad()
def prep_anchor_pred(kernel, XN, yN, tau2):
    KNN = kernel(XN, XN)
    if tau2 is not None:
        KNN = KNN + tau2 * torch.eye(XN.size(0), device=XN.device, dtype=XN.dtype)
    L, _ = cholesky_stable(KNN, jitter=1e-6)
    alpha = torch.cholesky_solve(yN.view(-1,1), L)
    return L, alpha

@torch.no_grad()
def predict_nystrom(kernel, X_test, XN, L_N, alpha_N, tau2, batch_size=256):
    mus, vars_ = [], []
    for s in range(0, X_test.size(0), batch_size):
        Xe = X_test[s:s+batch_size]
        K_sN = kernel(Xe, XN)
        K_ss = torch.diagonal(kernel(Xe, Xe))
        mu = (K_sN @ alpha_N).view(-1)
        v = torch.cholesky_solve(K_sN.T, L_N)
        var = (K_ss - torch.sum(K_sN * v.T, dim=1)).clamp_min(1e-12)
        var = var + tau2
        mus.append(mu); vars_.append(var)
    return torch.cat(mus), torch.cat(vars_)

# ------------------ Treino MAP (Nyström) ------------------
def train_map_nystrom(X_train, y_train, XN, yN, gp, epochs, batch_rest, lr, lr_eps, seed_batch, prior_on=1):
    kernel = MixtureNeuralKernel(gp)

    # ---- param groups ----
    params_main, params_eps = [], []
    for name, p in gp.named_parameters():
        if not p.requires_grad:
            continue
        if name == "raw_sigma_eps":
            params_eps.append(p)
        else:
            params_main.append(p)

    if (lr_eps is None) or (lr_eps <= 0) or (len(params_eps) == 0):
        # congela nugget na prática (não entra no optimizer)
        opt = Adam(params_main, lr=lr)
        lr_eps_show = 0.0
    else:
        opt = Adam(
            [
                {"params": params_main, "lr": lr},
                {"params": params_eps,  "lr": lr_eps},
            ]
        )
        lr_eps_show = lr_eps

    # ---- resto do seu código (igual) ----
    rng = torch.Generator(device=X_train.device)
    rng.manual_seed(seed_batch)

    n_train = X_train.size(0)
    N = XN.size(0)

    sd_train = float(y_train.std(unbiased=False).item() if n_train > 1 else 1.0)
    var_floor = (1e-6 * sd_train * sd_train)

    t0 = time.perf_counter()
    last = None

    for ep in range(epochs):
        opt.zero_grad()

        tau2 = gp.sigma_eps.pow(2)  # Tensor com grad
        L_N, alpha_N = prep_anchor_train(kernel, XN, yN, tau2=tau2)

        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L_N)))
        constN = yN.new_tensor(2.0 * math.pi).log() * N
        nll_N  = 0.5 * (yN @ alpha_N.view(-1) + logdet + constN)

        if n_train > N:
            pool = torch.arange(N, n_train, device=X_train.device)
            sel = torch.randint(0, pool.numel(), (min(batch_rest, pool.numel()),),
                                generator=rng, device=X_train.device)
            idx_b = pool[sel]
            Xb = X_train[idx_b]
            yb = y_train[idx_b]

            K_bN = kernel(Xb, XN)
            K_bb = torch.diagonal(kernel(Xb, Xb))
            mu_b = (K_bN @ alpha_N).view(-1)
            v = torch.cholesky_solve(K_bN.T, L_N)
            var_b = (K_bb - torch.sum(K_bN * v.T, dim=1)).clamp_min(1e-12)
            var_b = var_b + tau2

            const = yb.new_tensor(2.0 * math.pi).log()
            v_use = var_b.clamp_min(var_floor)
            terms = 0.5 * ((yb - mu_b)**2 / v_use + torch.log(v_use) + const)
            nll_rest = ((n_train - N) / mu_b.numel()) * torch.sum(terms)
        else:
            nll_rest = torch.tensor(0.0, device=X_train.device)

        prior_term = -weak_log_prior(gp, sd_train) if prior_on else torch.tensor(0.0, device=X_train.device)

        base_nll = nll_N + nll_rest
        loss = base_nll - prior_term
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gp.parameters(), 5.0)
        opt.step()

        last = float(loss.detach().cpu())
        if (ep % 10 == 0) or (ep == epochs - 1):
            print(f"[nystrom] ep {ep+1}/{epochs} | NLL={base_nll.detach().item():.3f} | "
                  f"prior={prior_term.detach().item():.3f} | loss={last:.3f} | "
                  f"sigma_eps={gp.sigma_eps.detach().item():.6g} | lr={lr:g} lr_eps={lr_eps_show:g}")

    return (time.perf_counter() - t0), last

# ------------------ Loader .pt ------------------
def load_data_pt(path: str, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except Exception:
        from torch.serialization import add_safe_globals
        import numpy as _np
        add_safe_globals([_np.core.multiarray._reconstruct])
        return torch.load(path, map_location=device, weights_only=True)

def resolve_Xy(d):
    X_keys = ["x_all","X_all","X","x","features","inputs"]
    y_keys = ["y_all","y","REALy","labels","target","targets","f_all","output"]
    X = None; y = None
    for k in X_keys:
        if k in d: X = d[k]; break
    for k in y_keys:
        if k in d: y = d[k]; break
    if X is None: raise KeyError(f"Não encontrei X. Chaves: {list(d.keys())}")
    if y is None: raise KeyError(f"Não encontrei y. Chaves: {list(d.keys())}")
    if not torch.is_tensor(X): X = torch.as_tensor(X)
    if not torch.is_tensor(y): y = torch.as_tensor(y)
    return X, y.view(-1)

# ------------------ Main ------------------
def main():
    ap = argparse.ArgumentParser(description="GP-Kmix MAP via Nyström (somente) — revisado.")
    ap.add_argument("--data_pt", type=str, required=True)
    ap.add_argument("--N", type=int, default=500)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_rest", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_eps", type=float, default=0.0, help="LR separado para o nugget. Se 0, nugget fica FIXO.")
    ap.add_argument("--anchors", choices=["first", "kmeans"], default="first")
    ap.add_argument("--kmeans_iters", type=int, default=8)
    ap.add_argument("--center_x", type=int, default=1, help="1: centraliza X por (X-0.5), se ainda não estiver centralizado no .pt")
    ap.add_argument("--seed_fit", type=int, default=0)

    # nugget: modo + init
    ap.add_argument("--sigma_eps_mode", choices=["train", "fix_true", "fix_value"], default="train")
    ap.add_argument("--sigma_eps_value", type=float, default=None, help="Usado se sigma_eps_mode=fix_value")
    ap.add_argument("--sigma_eps_init", choices=["default", "pt", "sim_rule"], default="default",
                    help="Chute inicial de sigma_eps: default=0.02*sd(y), pt=do .pt, sim_rule=sqrt(eta*mean diag Kmix)")
    ap.add_argument("--nugget_frac", type=float, default=0.04, help="eta em sigma_eps_init=sim_rule")

    # warm-start dos demais params
    ap.add_argument("--param_init", choices=["default", "pt"], default="default",
                    help="Inicialização de (sigma_b,sigma_v,sigma_u,sigma_a,alpha,w): default ou via true_params do .pt")

    ap.add_argument("--rel_eps_frac", type=float, default=0.05)
    ap.add_argument("--out_json", type=str, default="")
    ap.add_argument("--prior_on", type=int, default=1)
    args = ap.parse_args()

    seed_everything(args.seed_fit)

    # ---------- carrega dados ----------
    data = load_data_pt(args.data_pt, device=device)
    meta = data.get("meta", {})
    true_params = data.get("true_params", {})

    X_all, y_all = resolve_Xy(data)
    X_all = X_all.to(device=device, dtype=torch.get_default_dtype())
    y_all = y_all.to(device=device, dtype=torch.get_default_dtype())

    n_total, d = X_all.shape
    if args.n_train > n_total:
        raise ValueError(f"n_train={args.n_train} > n_total={n_total}")
    if args.N > args.n_train:
        raise ValueError(f"N={args.N} > n_train={args.n_train}")

    # ---------- centralização (não duplicar) ----------
    already_centered = bool(meta.get("center_x", False))
    do_center = bool(args.center_x) and (not already_centered)
    X_all_c = (X_all - 0.5) if do_center else X_all

    # ---------- split ----------
    X_train = X_all_c[:args.n_train]
    y_train_raw = y_all[:args.n_train]
    y_mean_train = y_train_raw.mean()
    y_train = y_train_raw - y_mean_train

    if n_total > args.n_train:
        idx_test = torch.arange(args.n_train, n_total, device=device)
    else:
        n_test = max(1, int(round(0.10 * args.n_train)))
        perm = torch.randperm(args.n_train, device=device)
        idx_test = perm[:n_test]
    X_test = X_all_c[idx_test]
    y_test = y_all[idx_test]

    sd_y = float(y_train_raw.std(unbiased=False).item() if y_train_raw.numel() > 1 else 1.0)
    eps_rel = max(1e-8, float(args.rel_eps_frac) * max(sd_y, 1e-12))

    print("\n===== DIAGNÓSTICO (treino, escala original) =====")
    print(f"n_total={n_total}, d={d}, n_train={args.n_train}, n_test={X_test.size(0)}, N={args.N}")
    print(f"mean(y_train)= {y_mean_train.item():.6f}")
    print(f"sd(y_train)  = {sd_y:.6f}")
    print(f"eps_rel      = {eps_rel:.3e}")
    print(f"meta(center_x)={already_centered} | do_center_now={do_center}")
    print(f"meta(use_nugget)={bool(meta.get('use_nugget', True))} | pt_sigma_eps={true_params.get('sigma_eps', None)}")

    # ---------- âncoras ----------
    if args.anchors == "kmeans":
        idxN = select_kmeans_anchors(X_train, N=args.N, iters=args.kmeans_iters, seed=args.seed_fit)
    else:
        idxN = torch.arange(args.N, device=device)

    XN = X_train[idxN]
    yN = y_train[idxN]

    # ---------- utilitários de init ----------
    def _logit(p: float) -> float:
        p = float(p)
        p = min(max(p, 1e-8), 1.0 - 1e-8)
        return math.log(p / (1.0 - p))

    def _set_params_from_pt(gp, tp: dict):
        # se faltar algo, mantém default
        with torch.no_grad():
            if "sigma_b" in tp:
                gp.raw_sigma_b.copy_(softplus_inv(float(tp["sigma_b"])).detach())
            if "sigma_v" in tp:
                gp.raw_sigma_v.copy_(softplus_inv(float(tp["sigma_v"])).detach())
            if "sigma_u" in tp:
                gp.raw_sigma_u.copy_(softplus_inv(float(tp["sigma_u"])).detach())
            if "sigma_a" in tp:
                gp.raw_sigma_a.copy_(softplus_inv(float(tp["sigma_a"])).detach())
            if "alpha" in tp:
                gp.raw_alpha.copy_(torch.tensor(_logit(float(tp["alpha"])), device=device, dtype=gp.raw_alpha.dtype))
            if "w" in tp:
                gp.raw_weight.copy_(torch.tensor(_logit(float(tp["w"])), device=device, dtype=gp.raw_weight.dtype))

    def _mean_kdiag_kmix(kernel: MixtureNeuralKernel, X: torch.Tensor, batch_size: int = 8192) -> float:
        # calcula mean_i Kmix(x_i,x_i) em O(n) usando fórmulas de diagonal
        p = kernel.gp
        sb2 = p.sigma_b.pow(2)
        sv2 = p.sigma_v.pow(2)
        su2 = p.sigma_u.pow(2)
        sa2 = p.sigma_a.pow(2)
        a = p.alpha
        w = p.w

        total = 0.0
        count = 0
        for s in range(0, X.size(0), batch_size):
            xb = X[s:s+batch_size]
            sq = (xb * xb).sum(dim=1)              # ||x||^2
            z2 = su2 * sq + sa2                    # sigma_z^2

            # k_s diagonal: (2/pi) * asin( (0.5*pi*z2)/(1+0.5*pi*z2) )
            arg = (0.5 * math.pi * z2) / (1.0 + 0.5 * math.pi * z2)
            arg = arg.clamp(-1 + 5e-6, 1 - 5e-6)
            k_s_diag = (2.0 / math.pi) * torch.asin(arg)

            # k_a diagonal (rho=1): a*z2 + (1-a)^2 * (z2/2)
            k_a_diag = a * z2 + ((1.0 - a) ** 2) * (0.5 * z2)

            kdiag = sb2 + sv2 * (w * k_s_diag + (1.0 - w) * k_a_diag)

            total += float(kdiag.sum().detach().cpu())
            count += int(kdiag.numel())
        return total / max(1, count)

    # ---------- modelo ----------
    gp = GPParams().to(device)

    # warm-start dos demais parâmetros
    if args.param_init == "pt":
        if isinstance(true_params, dict) and len(true_params) > 0:
            _set_params_from_pt(gp, true_params)
            print("[param:init] param_init=pt (sigma_b,sigma_v,sigma_u,sigma_a,alpha,w) inicializados do .pt quando disponíveis")
        else:
            print("[param:init] param_init=pt solicitado, mas true_params não existe no .pt -> mantendo default")

    # ---------- sigma_eps: init ----------
    # default: 0.02*sd(y)
    sigma0 = max(1e-6, 0.02 * sd_y)
    src0 = "default(0.02*sd(y))"

    if args.sigma_eps_init == "pt":
        sig_pt = true_params.get("sigma_eps", None)
        if sig_pt is not None:
            sigma0 = float(sig_pt)
            src0 = "pt"
        else:
            src0 = "pt(missing)->default"
    elif args.sigma_eps_init == "sim_rule":
        # usa regra da simulação: sigma_eps = sqrt(eta * mean diag Kmix)
        kernel_tmp = MixtureNeuralKernel(gp)
        meanK = _mean_kdiag_kmix(kernel_tmp, X_train, batch_size=8192)
        eta = float(args.nugget_frac)
        sigma0 = math.sqrt(max(1e-12, eta * meanK))
        src0 = f"sim_rule(eta={eta:g}, meanK={meanK:.5g})"

    with torch.no_grad():
        gp.raw_sigma_eps.copy_(softplus_inv(float(sigma0)).detach())
    print(f"[nugget:init] sigma_eps_init={args.sigma_eps_init} -> sigma_eps0={sigma0:.6g} (src={src0})")

    # ---------- sigma_eps: modo (train/fix) ----------
    if args.sigma_eps_mode == "train":
        gp.raw_sigma_eps.requires_grad_(True)
        if args.lr_eps is None or args.lr_eps <= 0:
            print("[nugget] sigma_eps_mode=train, mas lr_eps=0 -> sigma_eps fica FIXO no valor inicial (não entra no otimizador)")
        else:
            print("[nugget] sigma_eps_mode=train -> sigma_eps será estimado no MAP")
    elif args.sigma_eps_mode == "fix_true":
        sig = true_params.get("sigma_eps", None)
        if sig is None:
            raise ValueError("sigma_eps_mode=fix_true mas não encontrei true_params['sigma_eps'] no .pt")
        with torch.no_grad():
            gp.raw_sigma_eps.copy_(softplus_inv(float(sig)).detach())
        gp.raw_sigma_eps.requires_grad_(False)
        print(f"[nugget] sigma_eps_mode=fix_true | sigma_eps fixo = {float(sig):.6g}")
    else:  # fix_value
        if args.sigma_eps_value is None:
            raise ValueError("sigma_eps_mode=fix_value requer --sigma_eps_value")
        with torch.no_grad():
            gp.raw_sigma_eps.copy_(softplus_inv(float(args.sigma_eps_value)).detach())
        gp.raw_sigma_eps.requires_grad_(False)
        print(f"[nugget] sigma_eps_mode=fix_value | sigma_eps fixo = {float(args.sigma_eps_value):.6g}")

    # ---------- treino ----------
    print("\n== Treino MAP (Nyström) ==")
    t_train, last_loss = train_map_nystrom(
        X_train=X_train, y_train=y_train,
        XN=XN, yN=yN,
        gp=gp,
        epochs=args.epochs,
        batch_rest=args.batch_rest,
        lr=args.lr,
        lr_eps=args.lr_eps,
        seed_batch=args.seed_fit,
        prior_on=int(args.prior_on),
    )

    # ---------- predição ----------
    kernel = MixtureNeuralKernel(gp)
    tau2_t = gp.sigma_eps.pow(2).detach()  # tensor escalar sem grad p/ predição

    t0 = time.perf_counter()
    L_N, alpha_N = prep_anchor_pred(kernel, XN, yN, tau2=tau2_t)
    mu_c, var = predict_nystrom(kernel, X_test, XN, L_N, alpha_N, tau2=tau2_t, batch_size=256)
    mu = mu_c + y_mean_train
    t_pred = time.perf_counter() - t0
    t_total = t_train + t_pred

    # ---------- métricas ----------
    mets = compute_metrics_all(mu, var, y_test)
    mets_rel = compute_metrics_relative(mu, var, y_test, eps=eps_rel)

    y_std = max(1e-12, sd_y)
    mu_z = (mu - y_mean_train) / y_std
    y_test_z = (y_test - y_mean_train) / y_std
    var_z = var / (y_std ** 2)
    mets_z = compute_metrics_all(mu_z, var_z, y_test_z)

    print("\n===== RESULTADOS (teste) — Escala original =====")
    for k in ["MAE", "MSE", "RMSE", "MESE", "SDESE"]:
        print(f"{k:5s} = {mets[k]:.6f}")

    print("\n===== RESULTADOS (teste) — Relativas (|y|+eps_rel) =====")
    print(f"(Info) eps_rel = {eps_rel:.6e}")
    n_small = int((y_test.abs() < eps_rel).sum().item())
    print(f"(Info) Pontos com |y| < eps_rel: {n_small}/{y_test.numel()}")
    for k in ["MAE_Rel", "RMSE_Rel", "MESE_Rel", "SDESE_Rel"]:
        print(f"{k:9s} = {mets_rel[k]:.6f}")

    print("\n===== RESULTADOS (teste) — NORMALIZADAS (z-score, treino) =====")
    for k in ["MAE", "MSE", "RMSE", "MESE", "SDESE"]:
        print(f"{k}_z = {mets_z[k]:.6f}")

    print("\n===== TEMPOS (s) =====")
    print(f"Treino   : {t_train:.3f}")
    print(f"Predição : {t_pred:.3f}")
    print(f"Total    : {t_total:.3f}")

    # status único do nugget:
    eps_is_trainable = bool(gp.raw_sigma_eps.requires_grad)
    eps_is_updated = eps_is_trainable and (args.sigma_eps_mode == "train") and (args.lr_eps is not None) and (args.lr_eps > 0)
    if eps_is_updated:
        eps_status = "treinado"
    else:
        if eps_is_trainable and args.sigma_eps_mode == "train" and (args.lr_eps is None or args.lr_eps <= 0):
            eps_status = "fixo (lr_eps=0)"
        else:
            eps_status = "fixo"

    print("\n===== PARÂMETROS MAP =====")
    print(f"sigma_b = {gp.sigma_b.item():.6f}")
    print(f"sigma_v = {gp.sigma_v.item():.6f}")
    print(f"sigma_u = {gp.sigma_u.item():.6f}")
    print(f"sigma_a = {gp.sigma_a.item():.6f}")
    print(f"alpha   = {gp.alpha.item():.6f}")
    print(f"w       = {gp.w.item():.6f}")
    print(f"sigma_eps (dp) = {gp.sigma_eps.item():.6f}  ({eps_status})")

    # ---------- salvar json ----------
    if args.out_json:
        out = {
            "data_pt": args.data_pt,
            "meta": meta,
            "n_total": int(n_total),
            "d": int(d),
            "n_train": int(args.n_train),
            "n_test": int(X_test.size(0)),
            "N": int(args.N),
            "anchors": args.anchors,
            "center_x_arg": int(args.center_x),
            "center_x_meta": bool(already_centered),
            "did_center_now": bool(do_center),
            "sigma_eps_mode": args.sigma_eps_mode,
            "sigma_eps_init": args.sigma_eps_init,
            "nugget_frac": float(args.nugget_frac),
            "lr": float(args.lr),
            "lr_eps": float(args.lr_eps if args.lr_eps is not None else 0.0),
            "sigma_eps": float(gp.sigma_eps.item()),
            "sigma_eps_status": eps_status,
            "times": {"train_s": float(t_train), "pred_s": float(t_pred), "total_s": float(t_total)},
            "metrics": mets,
            "metrics_rel": mets_rel,
            "metrics_z": mets_z,
            "params_map": {
                "sigma_b": float(gp.sigma_b.item()),
                "sigma_v": float(gp.sigma_v.item()),
                "sigma_u": float(gp.sigma_u.item()),
                "sigma_a": float(gp.sigma_a.item()),
                "alpha": float(gp.alpha.item()),
                "w": float(gp.w.item()),
            },
            "true_params": true_params,
        }
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n[OK] Salvo JSON em: {args.out_json}")

if __name__ == "__main__":
    main()