# simulacao_gp_kmix.py
# ============================================================
# Geração de dados PG-Kmix (sintético OU a partir de X real)
#
# Revisões incluídas:
#  - Centralização opcional (default ON): X <- X - 0.5 (consistente com o treino)
#  - Nugget calibrado automaticamente (default ON):
#       sigma_eps^2 = nugget_frac * mean_i Kmix(x_i, x_i)
#       sigma_eps   = sqrt(nugget_frac * mean_diag)
#  - Replicações corretas: seed_x controla X, seed_y controla apenas Y
#  - Simulação via:
#       (a) Vecchia sequencial (aprox)  --sim_method vecchia
#       (b) Exata (Cholesky completo)  --sim_method exact (n pequeno)
#  - FIX PyTorch: randn_like(..., generator=...) não existe em algumas versões;
#       substituído por torch.randn(shape, generator=..., device=..., dtype=...)
#  - BUGFIX salvamento: var_rest agora é var_all[N0:] (antes estava errado)
#
# Observação:
#  - --sigma_eps é DESVIO-PADRÃO (DP) do nugget. Variância = sigma_eps^2.
# ============================================================

import os
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn


# -------------------------
# Kernel misto PG-Kmix
# -------------------------
class GPParams(nn.Module):
    def __init__(self):
        super().__init__()
        # parâmetros "raw" (alpha e w passam por sigmoid)
        self.raw_sigma_b = nn.Parameter(torch.tensor(1.0))
        self.raw_sigma_v = nn.Parameter(torch.tensor(1.0))
        self.raw_sigma_u = nn.Parameter(torch.tensor(1.0))
        self.raw_sigma_a = nn.Parameter(torch.tensor(1.0))
        self.raw_alpha   = nn.Parameter(torch.tensor(0.0))  # sigmoid -> 0.5
        self.raw_weight  = nn.Parameter(torch.tensor(0.0))  # sigmoid -> 0.5

    @property
    def sigma_b(self): return self.raw_sigma_b
    @property
    def sigma_v(self): return self.raw_sigma_v
    @property
    def sigma_u(self): return self.raw_sigma_u
    @property
    def sigma_a(self): return self.raw_sigma_a
    @property
    def alpha(self):   return torch.sigmoid(self.raw_alpha)
    @property
    def w(self):       return torch.sigmoid(self.raw_weight)


class MixtureNeuralKernel(nn.Module):
    """
    K(x,x') = sigma_b^2 + sigma_v^2 * [ w * k_s(x,x') + (1-w) * k_a(x,x') ]
    k_s ~ família arco-seno (aprox erf/tanh/sigmoid)
    k_a ~ ReLU/LeakyReLU misto (alpha controla leak)
    """
    def __init__(self, gp_params: GPParams):
        super().__init__()
        self.gp = gp_params

    def forward(self, x1, x2):
        sigma_b, sigma_v, sigma_u, sigma_a, alpha, w = (
            self.gp.sigma_b, self.gp.sigma_v, self.gp.sigma_u,
            self.gp.sigma_a, self.gp.alpha, self.gp.w
        )

        # norm^2
        sq1 = (x1**2).sum(dim=1, keepdim=True)  # [n1,1]
        sq2 = (x2**2).sum(dim=1, keepdim=True)  # [n2,1]

        # sigma_z(x) = sqrt(sigma_u^2 * ||x||^2 + sigma_a^2)
        z1  = torch.sqrt(sigma_u**2 * sq1 + sigma_a**2 + 1e-12)  # [n1,1]
        z2  = torch.sqrt(sigma_u**2 * sq2 + sigma_a**2 + 1e-12)  # [n2,1]

        # cov pré-ativação: sigma_u^2 x.x' + sigma_a^2
        cov  = sigma_u**2 * (x1 @ x2.T) + sigma_a**2  # [n1,n2]
        denom = (z1 @ z2.T).clamp_min(1e-12)          # [n1,n2]
        rho   = (cov / denom).clamp(-1 + 1e-6, 1 - 1e-6)
        theta = torch.acos(rho)

        # k_s (arcsin)
        a1 = 1.0 + 0.5 * torch.pi * (z1**2)                  # [n1,1]
        a2 = 1.0 + 0.5 * torch.pi * (z2**2)                  # [n2,1]
        denom_as = torch.sqrt((a1 @ a2.T).clamp_min(1e-12))   # [n1,n2]
        arg = ((0.5 * torch.pi) * cov / denom_as).clamp(-1 + 1e-6, 1 - 1e-6)
        k_s = (2.0 / torch.pi) * torch.arcsin(arg)

        # k_a (ReLU/LeakyReLU)
        relu_like = torch.sqrt((1 - rho**2).clamp_min(0.0)) + rho * (torch.pi - theta)
        zprod = z1 @ z2.T
        k_a = alpha * rho * zprod + ((1 - alpha)**2) * (zprod / (2.0 * torch.pi)) * relu_like

        K = sigma_b**2 + sigma_v**2 * (w * k_s + (1 - w) * k_a)

        # simetrização (se x1==x2)
        if x1.data_ptr() == x2.data_ptr() and x1.shape[0] == x2.shape[0]:
            K = 0.5 * (K + K.T)
        return K


# -------------------------
# Numérico
# -------------------------
def cholesky_stable(K, jitter=1e-8, max_tries=9, grow=10.0):
    K = 0.5*(K + K.T)
    I = torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
    j = float(jitter)
    for _ in range(max_tries):
        try:
            return torch.linalg.cholesky(K + j*I), j
        except RuntimeError:
            j *= grow
    return torch.linalg.cholesky(K + j*I), j


def inv_sigmoid(p: float) -> float:
    p = float(p)
    eps = 1e-8
    p = min(max(p, eps), 1 - eps)
    return math.log(p/(1-p))


# -------------------------
# Compat helper: randn_like com generator
# (evita erro em versões antigas do torch)
# -------------------------
def randn_like_gen(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    return torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)


# -------------------------
# Transformações de X (dados reais)
# -------------------------
def transform_minmax(X):
    xmin, xmax = X.min(dim=0).values, X.max(dim=0).values
    rng = (xmax - xmin).clamp_min(1e-12)
    return (X - xmin) / rng


def transform_rank_uniform(X):
    # mapeia cada coluna para U(0,1) via ranks (preserva cópula)
    n, d = X.shape
    U = torch.empty_like(X)
    for c in range(d):
        col = X[:, c]
        order = torch.argsort(col)
        inv   = torch.empty_like(order)
        inv[order] = torch.arange(n, device=X.device)
        U[:, c] = (inv.to(torch.float32) + 0.5) / n  # centros das estratas
    return U


def transform_lhs_order_preserving(X, jitter=0.0, seed=0):
    """
    LHS por coluna preservando ordem/ranks.
    jitter=0.0 -> centros (rank_uniform)
    jitter in (0,1] -> u=(rank + U[0,1)*jitter)/n (mantém monotonicidade)
    """
    g = torch.Generator(device=X.device)
    g.manual_seed(int(seed))
    n, d = X.shape
    U = torch.empty_like(X)
    for c in range(d):
        col = X[:, c]
        order = torch.argsort(col)
        inv   = torch.empty_like(order)
        inv[order] = torch.arange(n, device=X.device)
        if jitter and jitter > 0:
            delta = torch.rand(n, generator=g, device=X.device) * min(1.0, float(jitter))
        else:
            delta = torch.full((n,), 0.5, device=X.device)
        U[:, c] = (inv.to(torch.float32) + delta) / n
    return U


# -------------------------
# Carregar X real
# -------------------------
def load_real_X(source: str):
    source = (source or "").strip().lower()
    if source == "covtype":
        from sklearn.datasets import fetch_covtype
        ds = fetch_covtype()  # (581012, 54)
        X = torch.tensor(ds.data, dtype=torch.float32)
        return X
    raise ValueError(f"x_source desconhecido: {source!r}")


# -------------------------
# Diagonal média de K(x,x) em O(n·d) (sem matriz n×n)
# para calibrar nugget: sigma_eps^2 = nugget_frac * mean_diag
# -------------------------
@torch.no_grad()
def mean_kmix_diag(gp: GPParams, x_all: torch.Tensor, batch: int = 8192) -> float:
    sb = gp.sigma_b
    sv = gp.sigma_v
    su = gp.sigma_u
    sa = gp.sigma_a
    a  = gp.alpha
    w  = gp.w

    n = x_all.shape[0]
    acc = 0.0
    seen = 0

    for s in range(0, n, batch):
        X = x_all[s:s+batch]
        sq = (X**2).sum(dim=1)  # ||x||^2
        sigma_z2 = (su**2) * sq + (sa**2)  # σ_z^2

        # kappa_suave(σ_z^2) = (2/pi) asin( t / (1+t) ),  t = (pi/2)*σ_z^2
        t = (0.5 * torch.pi) * sigma_z2
        arg = (t / (1.0 + t)).clamp(-1 + 1e-6, 1 - 1e-6)
        kappa_suave = (2.0 / torch.pi) * torch.arcsin(arg)

        # kappa_ang(σ_z^2) = alpha*σ_z^2 + ((1-alpha)^2/2)*σ_z^2
        kappa_ang = a * sigma_z2 + 0.5 * ((1 - a)**2) * sigma_z2

        Kdiag = (sb**2) + (sv**2) * (w * kappa_suave + (1 - w) * kappa_ang)

        acc += float(Kdiag.sum().item())
        seen += int(Kdiag.numel())

    return acc / max(1, seen)


# -------------------------
# Simulação exata: f ~ N(0, K)
# -------------------------
@torch.no_grad()
def sample_exact_cholesky(x_all, kernel_fn, jitter=1e-8, seed_y: int = 0):
    n = x_all.shape[0]
    K = kernel_fn(x_all, x_all)
    L, jit = cholesky_stable(K, jitter=jitter, max_tries=10)
    g = torch.Generator(device=x_all.device)
    g.manual_seed(int(seed_y))
    z = torch.randn(n, generator=g, device=x_all.device, dtype=x_all.dtype)
    f = L @ z
    return f, {"jitter_used": jit}


# -------------------------
# Simulação via Vecchia sequencial (aprox)
# -------------------------
@torch.no_grad()
def sample_conditional_sequence_vecchia(
    x_all, kernel_fn,
    N_init=500, k=500,
    use_nugget=False, sigma_eps=0.2,
    jitter_num=1e-8,
    log_every=2000,
    seed_y: int = 0
):
    """
    Vecchia sequencial: f_1..f_n por condicionais em k vizinhos.
    seed_y controla a parte estocástica (replicações) sem mudar X.
    """
    n_total = x_all.shape[0]
    device = x_all.device
    dtype  = x_all.dtype

    g = torch.Generator(device=device)
    g.manual_seed(int(seed_y))

    f_all   = torch.zeros(n_total, dtype=dtype, device=device)
    mu_all  = torch.zeros(n_total, dtype=dtype, device=device)
    var_all = torch.zeros(n_total, dtype=dtype, device=device)
    idx_viz = {}

    # Bloco inicial (exato)
    X0 = x_all[:N_init]
    K0 = kernel_fn(X0, X0)

    try:
        e = torch.linalg.eigvalsh((K0 + K0.T) / 2)
        print(f"[Check] min eigen(K0) = {e.min().item():.3e}")
    except Exception:
        print("[Check] eigvalsh falhou (ok).")

    L0, jitter_used0 = cholesky_stable(K0, jitter=jitter_num, max_tries=9)
    print(f"[init] jitter usado no bloco inicial: {jitter_used0:.1e}")

    z0 = torch.randn(N_init, generator=g, device=device, dtype=dtype)
    f_all[:N_init]  = L0 @ z0
    mu_all[:N_init] = 0.0
    var_all[:N_init]= torch.diag(K0)

    # Sequência condicional
    for j in range(N_init, n_total):
        xj = x_all[j].unsqueeze(0)
        Xp = x_all[:j]
        fp = f_all[:j]

        d = torch.norm(Xp - xj, dim=1)
        k_eff = min(int(k), j)
        nn_idx = torch.topk(d, k=k_eff, largest=False).indices
        Xn = Xp[nn_idx]
        fn = fp[nn_idx].unsqueeze(1)

        K_nn = kernel_fn(Xn, Xn)
        K_jn = kernel_fn(xj, Xn)
        K_jj = kernel_fn(xj, xj).squeeze()

        if K_jj <= 0:
            raise RuntimeError(f"K(xj,xj) <= 0 em j={j}: {K_jj.item():.3e}")

        L_nn, _ = cholesky_stable(K_nn, jitter=jitter_num, max_tries=9)
        mu_j = (K_jn @ torch.cholesky_solve(fn, L_nn)).view(())
        v    = torch.cholesky_solve(K_jn.T, L_nn)
        var_j = (K_jj - (K_jn @ v).view(())).clamp_min(1e-12)

        f_all[j]  = mu_j + torch.sqrt(var_j) * torch.randn((), generator=g, device=device, dtype=dtype)
        mu_all[j] = mu_j
        var_all[j]= var_j
        idx_viz[j]= nn_idx

        if (j - N_init) % int(log_every) == 0:
            print(f"[{j}] mu={mu_j.item():.4f}, var={var_j.item():.3e} (k={k_eff})")

    if use_nugget:
        y_all = f_all + float(sigma_eps) * randn_like_gen(f_all, g)
    else:
        y_all = f_all.clone()

    return f_all, y_all, mu_all, var_all, idx_viz


# -------------------------
# Desenho estratificado fallback (se src.utils.stratified_design não existir)
# -------------------------
def stratified_design_fallback(n, d, eps=0.05, seed=0, device="cpu", dtype=torch.float32):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    U = torch.empty((n, d), device=device, dtype=dtype)
    base = (torch.arange(n, device=device, dtype=dtype) + 0.5) / n
    for j in range(d):
        perm = torch.randperm(n, generator=g, device=device)
        col = base[perm]
        if eps and eps > 0:
            col = (col + (torch.rand(n, generator=g, device=device, dtype=dtype) - 0.5) * eps).clamp(0.0, 1.0)
        U[:, j] = col
    return U


# -------------------------
# Main / CLI
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="Gerador PG-Kmix (Vecchia aprox ou Exato via Cholesky).")

    # método de simulação
    ap.add_argument("--sim_method", choices=["vecchia", "exact"], default="vecchia")
    ap.add_argument("--exact_max_n", type=int, default=4000,
                    help="limite de segurança para sim_method=exact (memória O(n^2))")

    # nugget
    ap.add_argument("--use_nugget", type=int, default=1)
    ap.add_argument("--sigma_eps", type=float, default=0.2,
                    help="DP do nugget (sigma_eps). Variância = sigma_eps^2.")
    ap.add_argument("--auto_sigma_eps", type=int, default=1,
                    help="1: sigma_eps^2 = nugget_frac * mean_i K(x_i,x_i)")
    ap.add_argument("--nugget_frac", type=float, default=0.04)

    # tamanhos / desenho
    ap.add_argument("--n_total", type=int, default=50000)
    ap.add_argument("--dim", type=int, default=10)  # só sintético
    ap.add_argument("--n_init", type=int, default=500)
    ap.add_argument("--k_neigh", type=int, default=500)
    ap.add_argument("--jitter_num", type=float, default=1e-8)
    ap.add_argument("--log_every", type=int, default=2000)

    # seeds separados
    ap.add_argument("--seed_x", type=int, default=42, help="seed para gerar/selecionar X")
    ap.add_argument("--seed_y", type=int, default=0, help="seed para gerar apenas Y (replicações)")

    # centralização
    ap.add_argument("--center_x", type=int, default=1,
                    help="1: X <- X-0.5 (recomendado). 0: mantém X em [0,1].")

    # I/O
    ap.add_argument("--outdir", type=str, default="./dados_simulados")
    ap.add_argument("--outfile_prefix", type=str, default="dados_pogamp")

    # hiperparâmetros verdadeiros
    ap.add_argument("--true_sigma_b", type=float, default=None)
    ap.add_argument("--true_sigma_v", type=float, default=None)
    ap.add_argument("--true_sigma_u", type=float, default=None)
    ap.add_argument("--true_sigma_a", type=float, default=None)
    ap.add_argument("--true_alpha", type=float, default=None)
    ap.add_argument("--true_w", type=float, default=None)

    # fonte de X
    ap.add_argument("--x_source", type=str, default="", help="'' (sintético) | covtype (real)")

    # sintético
    ap.add_argument("--x_design", type=str, choices=["stratified", "uniform"],
                    default="uniform")
    ap.add_argument("--stratified_eps", type=float, default=0.05)

    # transformação para X real
    ap.add_argument("--x_transform", type=str, choices=["minmax", "rank_uniform", "lhs"],
                    default="minmax")
    ap.add_argument("--lhs_jitter", type=float, default=0.0)
    ap.add_argument("--transform_seed", type=int, default=0)

    # device/dtype
    ap.add_argument("--device", type=str, default="cpu", help="'cpu' ou 'cuda' (se disponível)")
    ap.add_argument("--dtype", type=str, choices=["float32", "float64"], default="float32")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    # -------------------------
    # Preparação de X (seed_x)
    # -------------------------
    t_x0 = time.time()
    torch.manual_seed(int(args.seed_x))
    np.random.seed(int(args.seed_x))

    if args.x_source:
        X_full = load_real_X(args.x_source).to(device=device, dtype=dtype)
        n_avail, d_avail = X_full.shape
        if args.n_total > n_avail:
            raise ValueError(f"n_total={args.n_total} > n_avail={n_avail} do x_source={args.x_source}")

        rng = np.random.default_rng(int(args.seed_x))
        idx = torch.tensor(rng.choice(n_avail, size=args.n_total, replace=False),
                           dtype=torch.long, device=device)
        X_sel = X_full[idx]

        if args.x_transform == "minmax":
            x_all = transform_minmax(X_sel)
            tag_x = "Xminmax"
        elif args.x_transform == "rank_uniform":
            x_all = transform_rank_uniform(X_sel)
            tag_x = "Xrank"
        else:
            x_all = transform_lhs_order_preserving(X_sel, jitter=args.lhs_jitter, seed=args.transform_seed)
            tag_x = f"XLHSj{args.lhs_jitter:g}"

        meta_x = {
            "x_source": args.x_source,
            "x_transform": args.x_transform,
            "lhs_jitter": float(args.lhs_jitter),
            "transform_seed": int(args.transform_seed),
            "n_avail": int(n_avail),
            "d_avail": int(d_avail),
            "idx_sampled": idx.detach().cpu().numpy(),
        }
        d_eff = int(x_all.shape[1])
    else:
        if args.x_design == "stratified":
            try:
                from src.utils import stratified_design
                x_all = stratified_design(args.n_total, args.dim, eps=args.stratified_eps, seed=args.seed_x)
                x_all = torch.as_tensor(x_all, device=device, dtype=dtype)
                tag_x = "Xstrat"
            except Exception as e:
                print(f"[warn] stratified_design indisponível ({e}); usando fallback estratificado.")
                x_all = stratified_design_fallback(args.n_total, args.dim, eps=args.stratified_eps,
                                                   seed=args.seed_x, device=device, dtype=dtype)
                tag_x = "XstratFB"
        else:
            gX = torch.Generator(device=device)
            gX.manual_seed(int(args.seed_x))
            x_all = torch.rand(args.n_total, args.dim, generator=gX, device=device, dtype=dtype)
            tag_x = "Xunif"

        meta_x = {
            "x_source": "",
            "x_design": args.x_design,
            "stratified_eps": float(args.stratified_eps),
        }
        d_eff = int(x_all.shape[1])

    # Centralização (default ON)
    if int(args.center_x) == 1:
        x_all = x_all - 0.5
        meta_x["center_x"] = True
    else:
        meta_x["center_x"] = False

    x_prep_time_s = time.time() - t_x0

    # -------------------------
    # Parâmetros verdadeiros
    # -------------------------
    gp_params = GPParams().to(device=device, dtype=dtype)
    with torch.no_grad():
        if args.true_sigma_b is not None:
            gp_params.raw_sigma_b.copy_(torch.tensor(float(args.true_sigma_b), device=device, dtype=dtype))
        if args.true_sigma_v is not None:
            gp_params.raw_sigma_v.copy_(torch.tensor(float(args.true_sigma_v), device=device, dtype=dtype))
        if args.true_sigma_u is not None:
            gp_params.raw_sigma_u.copy_(torch.tensor(float(args.true_sigma_u), device=device, dtype=dtype))
        if args.true_sigma_a is not None:
            gp_params.raw_sigma_a.copy_(torch.tensor(float(args.true_sigma_a), device=device, dtype=dtype))
        if args.true_alpha is not None:
            gp_params.raw_alpha.copy_(torch.tensor(inv_sigmoid(args.true_alpha), device=device, dtype=dtype))
        if args.true_w is not None:
            gp_params.raw_weight.copy_(torch.tensor(inv_sigmoid(args.true_w), device=device, dtype=dtype))

    p = gp_params
    print(
        "🎯 Parâmetros verdadeiros (dp | var): "
        f"sigma_b={p.sigma_b.item():.3f} | {float(p.sigma_b.item() ** 2):.3f}, "
        f"sigma_v={p.sigma_v.item():.3f} | {float(p.sigma_v.item() ** 2):.3f}, "
        f"sigma_u={p.sigma_u.item():.3f} | {float(p.sigma_u.item() ** 2):.3f}, "
        f"sigma_a={p.sigma_a.item():.3f} | {float(p.sigma_a.item() ** 2):.3f}, "
        f"alpha={p.alpha.item():.3f}, w={p.w.item():.3f}"
    )

    kernel = MixtureNeuralKernel(gp_params).to(device=device, dtype=dtype)

    # -------------------------
    # Nugget: manual ou auto
    # -------------------------
    use_nugget = bool(int(args.use_nugget))
    sigma_eps = float(args.sigma_eps)

    if use_nugget and int(args.auto_sigma_eps) == 1:
        mean_diag = mean_kmix_diag(gp_params, x_all, batch=8192)
        sigma_eps = math.sqrt(float(args.nugget_frac) * mean_diag)
        print(f"[nugget:auto] mean K(x,x)={mean_diag:.6f} | "
              f"frac={float(args.nugget_frac):.3f} -> sigma_eps={sigma_eps:.6f} (var={sigma_eps*sigma_eps:.6f})")
    else:
        if use_nugget:
            print(f"[nugget:manual] sigma_eps={sigma_eps:.6f} (DP) | var={sigma_eps*sigma_eps:.6f}")
        else:
            print("[nugget] desligado (use_nugget=0).")

    print(
        f"📦 Simulação: method={args.sim_method}, USE_NUGGET={use_nugget}, sigma_eps={sigma_eps:.3e}, "
        f"seed_x={args.seed_x}, seed_y={args.seed_y}, "
        f"N_INIT={args.n_init}, k={args.k_neigh}, n_total={args.n_total}, d={d_eff}, "
        f"fonte={'real:' + args.x_source if args.x_source else 'sintético'}, "
        f"design/transform={meta_x.get('x_transform', meta_x.get('x_design'))}, "
        f"center_x={meta_x.get('center_x', False)}"
    )

    # -------------------------
    # Simulação (f, y)
    # -------------------------
    t_sim0 = time.time()
    extra = {}

    with torch.no_grad():
        if args.sim_method == "exact":
            if args.n_total > int(args.exact_max_n):
                raise ValueError(
                    f"sim_method=exact com n_total={args.n_total} excede exact_max_n={args.exact_max_n}. "
                    f"Ajuste exact_max_n por sua conta/risco ou use vecchia."
                )
            f_all, extra = sample_exact_cholesky(
                x_all, kernel, jitter=float(args.jitter_num), seed_y=int(args.seed_y)
            )
            mu_all = torch.zeros_like(f_all)
            var_all = torch.full_like(f_all, float("nan"))
            idx_viz = {}

            if use_nugget:
                g = torch.Generator(device=device)
                g.manual_seed(int(args.seed_y))
                y_all = f_all + sigma_eps * randn_like_gen(f_all, g)
            else:
                y_all = f_all.clone()

        else:
            f_all, y_all, mu_all, var_all, idx_viz = sample_conditional_sequence_vecchia(
                x_all=x_all, kernel_fn=kernel,
                N_init=int(args.n_init), k=int(args.k_neigh),
                use_nugget=use_nugget, sigma_eps=sigma_eps,
                jitter_num=float(args.jitter_num),
                log_every=int(args.log_every),
                seed_y=int(args.seed_y)
            )

    sim_time_s = time.time() - t_sim0
    total_time_s = x_prep_time_s + sim_time_s

    # -------------------------
    # Salvar
    # -------------------------
    N0 = int(args.n_init)
    meta = {
        "sim_method": args.sim_method,
        "use_nugget": use_nugget,
        "sigma_eps": float(sigma_eps),
        "nugget_frac": float(args.nugget_frac),
        "auto_sigma_eps": bool(int(args.auto_sigma_eps)),
        "n_total": int(args.n_total),
        "dim": int(d_eff),
        "seed_x": int(args.seed_x),
        "seed_y": int(args.seed_y),
        "n_init": int(args.n_init),
        "k_neigh": int(args.k_neigh),
        "jitter_num": float(args.jitter_num),
        "x_prep_time_s": float(x_prep_time_s),
        "sim_time_s": float(sim_time_s),
        "total_time_s": float(total_time_s),
        "device": str(device),
        "dtype": args.dtype,
    }
    meta.update(meta_x)
    meta.update({f"extra_{k}": v for k, v in extra.items()})

    data = {
        "meta": meta,
        "x_all": x_all.detach().cpu(),
        "f_all_latent": f_all.detach().cpu(),
        "y_all": y_all.detach().cpu(),
        "mu_all": mu_all.detach().cpu(),
        "var_all": var_all.detach().cpu(),
        "idx_vizinhos": {int(k): v.detach().cpu() for k, v in idx_viz.items()},

        # separações úteis (não confundir com âncoras do Nyström)
        "x_N": x_all[:N0].detach().cpu(),
        "f_N_latent": f_all[:N0].detach().cpu(),
        "y_N": y_all[:N0].detach().cpu(),
        "mu_N": mu_all[:N0].detach().cpu(),
        "var_N": var_all[:N0].detach().cpu(),
        "x_rest": x_all[N0:].detach().cpu(),
        "f_rest_latent": f_all[N0:].detach().cpu(),
        "y_rest": y_all[N0:].detach().cpu(),
        "mu_rest": mu_all[N0:].detach().cpu(),
        # BUGFIX:
        "var_rest": var_all[N0:].detach().cpu(),

        "true_params": {
            "sigma_b": gp_params.sigma_b.item(),
            "sigma_b2": float(gp_params.sigma_b.item()**2),
            "sigma_v": gp_params.sigma_v.item(),
            "sigma_v2": float(gp_params.sigma_v.item()**2),
            "sigma_u": gp_params.sigma_u.item(),
            "sigma_u2": float(gp_params.sigma_u.item()**2),
            "sigma_a": gp_params.sigma_a.item(),
            "sigma_a2": float(gp_params.sigma_a.item()**2),
            "alpha": gp_params.alpha.item(),
            "w": gp_params.w.item(),
            "raw_alpha": gp_params.raw_alpha.item(),
            "raw_weight": gp_params.raw_weight.item(),
            "sigma_eps": float(sigma_eps),
        },
    }

    tag_nug = "withNUG" if use_nugget else "noNUG"
    tag_src = f"Xreal-{args.x_source}-{meta_x.get('x_transform', 'X')}" if args.x_source else meta_x.get("x_design", "X")
    tag_center = "Ctr" if meta_x.get("center_x", False) else "NoCtr"
    tag_method = "EXACT" if args.sim_method == "exact" else "VECCH"

    fname = (
        f"{args.outfile_prefix}_{tag_method}_{tag_nug}_{tag_center}_{tag_src}"
        f"_n{args.n_total}_d{d_eff}_N0{N0}_k{args.k_neigh}"
        f"_sx{args.seed_x}_sy{args.seed_y}.pt"
    )
    path = os.path.join(args.outdir, fname)
    torch.save(data, path)

    print(f"⏱️ Tempo prep X: {x_prep_time_s:.2f} s | Tempo sim: {sim_time_s:.2f} s | Total: {total_time_s:.2f} s")
    print(f"💾 Dados salvos em: {path}")
    print(f"✅ Shapes: x_all={tuple(x_all.shape)}, y_all={tuple(y_all.shape)}")


if __name__ == "__main__":
    main()
