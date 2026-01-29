import matplotlib.pyplot as plt

import torch


def stratified_design(n: int, d: int, eps: float = 0.05, seed: int = None) -> torch.Tensor:
    """
    Gera pontos estratificados no hipercubo [0,1]^d para maximizar a diversidade radial.

    Alterna pontos entre os cantos (próximos de [0,0,...,0]) e bordas (próximos de [1,1,...,1]).

    Retorna: tensor (n × d) em torch.float32
    """
    if not (0 < eps < 0.5):
        raise ValueError("eps must be entre 0 e 0.5")

    if seed is not None:
        torch.manual_seed(seed)

    n_outer = n // 2
    n_inner = n - n_outer

    inner = eps * torch.rand(n_inner, d)
    outer = (1 - eps) + eps * torch.rand(n_outer, d)

    X = torch.empty(n, d)
    X[0::2] = inner[:len(X[0::2])]
    X[1::2] = outer[:len(X[1::2])]

    return X


# def plot_parametros_estimados(parametros_est, parametros_true):
#     """
#     Plota a comparação entre os parâmetros estimados e os verdadeiros.
#     """
#     nomes = list(parametros_true.keys())
#     valores_true = [parametros_true[k] for k in nomes]
#     valores_est = [parametros_est[k] for k in nomes]
#
#     x = range(len(nomes))
#     width = 0.35
#
#     plt.figure(figsize=(10, 6))
#     plt.bar([xi - width/2 for xi in x], valores_true, width=width, label='Verdadeiro')
#     plt.bar([xi + width/2 for xi in x], valores_est, width=width, label='Estimado')
#     plt.xticks(ticks=x, labels=nomes)
#     plt.ylabel('Valor')
#     plt.title('Comparação dos parâmetros estimados vs. verdadeiros')
#     plt.legend()
#     plt.grid(True, linestyle='--', alpha=0.5)
#     plt.tight_layout()
#     plt.show()


# -*- coding: utf-8 -*-
import numpy as np
import torch
import matplotlib.pyplot as plt

# ========= Helpers =========
def stratified_radial(n: int, d: int, eps: float = 0.05, seed: int = None) -> torch.Tensor:
    """Metade perto do centro (0), metade perto da fronteira (1,...,1)."""
    if seed is not None:
        torch.manual_seed(seed)
    n_outer = n // 2
    n_inner = n - n_outer
    inner = eps * torch.rand(n_inner, d)
    outer = (1 - eps) + eps * torch.rand(n_outer, d)
    X = torch.empty(n, d)
    X[0::2] = inner[:len(X[0::2])]
    X[1::2] = outer[:len(X[1::2])]
    return X.float()

def stratified_multicorner(n: int, d: int, eps: float = 0.05, seed: int = None) -> torch.Tensor:
    """Metade perto do centro (0), metade espalhada por múltiplos vértices de {0,1}^d (aumenta variação angular)."""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    n_outer = n // 2
    n_inner = n - n_outer
    inner = eps * torch.rand(n_inner, d)
    corners = torch.from_numpy(np.random.randint(0, 2, size=(n_outer, d))).float()
    jitter  = eps * torch.rand(n_outer, d)
    outer   = corners * (1 - eps) + jitter
    X = torch.empty(n, d)
    X[0::2] = inner[:len(X[0::2])]
    X[1::2] = outer[:len(X[1::2])]
    return X.float()

def r2_over_d(X: torch.Tensor) -> np.ndarray:
    return (X.pow(2).sum(dim=1) / X.shape[1]).cpu().numpy()

def sample_rho(X: torch.Tensor, n_pairs: int = 40000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx_i = rng.integers(0, n, size=n_pairs)
    idx_j = rng.integers(0, n, size=n_pairs)
    xi = X[idx_i].cpu().numpy()
    xj = X[idx_j].cpu().numpy()
    ni = np.linalg.norm(xi, axis=1) + 1e-12
    nj = np.linalg.norm(xj, axis=1) + 1e-12
    return (xi * xj).sum(axis=1) / (ni * nj)

# ========= Config =========
seed = 42
np.random.seed(seed); torch.manual_seed(seed)
bins = 40
n = 8000
eps = 0.05
d_list = [2, 10, 50]
d_focus = 10

# ========= FIGURA 1: concentração sob uniforme (d=2,10,50) =========
fig1, axes1 = plt.subplots(2, 3, figsize=(15, 8))
for j, d in enumerate(d_list):
    X_unif = torch.rand(n, d)
    # Radial
    ax = axes1[0, j]
    ax.hist(r2_over_d(X_unif), bins=bins, density=True, alpha=0.85)
    ax.set_title(f"Unif [0,1]^{d} — $r^2/d$")
    ax.set_xlabel("$r^2/d$")
    ax.set_ylabel("Densidade")
    # Angular
    ax = axes1[1, j]
    rho = sample_rho(X_unif, n_pairs=40000, seed=seed)
    ax.hist(rho, bins=bins, density=True, alpha=0.85)
    ax.set_title(f"Unif [0,1]^{d} — $\\rho(x,x')$")
    ax.set_xlabel("$\\rho(x,x')$")
    ax.set_ylabel("Densidade")

fig1.suptitle("Concentração radial e angular sob amostragem uniforme", y=0.98, fontsize=14)
fig1.tight_layout()
plt.show()

# ========= FIGURA 2: d=10, Uniforme vs Estratificado (radial e multicantos) =========
# Dados
d = d_focus
X_unif = torch.rand(n, d)
X_str_rad = stratified_radial(n, d, eps=eps, seed=seed)
X_str_mc  = stratified_multicorner(n, d, eps=eps, seed=seed)

# Pré-cálculos
r2d_un  = r2_over_d(X_unif)
r2d_sr  = r2_over_d(X_str_rad)
r2d_smc = r2_over_d(X_str_mc)
rho_un  = sample_rho(X_unif, n_pairs=40000, seed=seed)
rho_sr  = sample_rho(X_str_rad, n_pairs=40000, seed=seed)
rho_smc = sample_rho(X_str_mc,  n_pairs=40000, seed=seed)

fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))

# Linha 1: r^2/d
axes2[0,0].hist(r2d_un,  bins=bins, density=True, alpha=0.85)
axes2[0,0].set_title("Uniforme — $r^2/d$")
axes2[0,0].set_xlabel("$r^2/d$")
axes2[0,0].set_ylabel("Densidade")

axes2[0,1].hist(r2d_sr,  bins=bins, density=True, alpha=0.85)
axes2[0,1].set_title("Estrat. radial — $r^2/d$")
axes2[0,1].set_xlabel("$r^2/d$")
axes2[0,1].set_ylabel("Densidade")

axes2[0,2].hist(r2d_smc, bins=bins, density=True, alpha=0.85)
axes2[0,2].set_title("Estrat. multicantos — $r^2/d$")
axes2[0,2].set_xlabel("$r^2/d$")
axes2[0,2].set_ylabel("Densidade")

# Linha 2: rho
axes2[1,0].hist(rho_un,  bins=bins, density=True, alpha=0.85)
axes2[1,0].set_title("Uniforme — $\\rho(x,x')$")
axes2[1,0].set_xlabel("$\\rho(x,x')$")
axes2[1,0].set_ylabel("Densidade")

axes2[1,1].hist(rho_sr,  bins=bins, density=True, alpha=0.85)
axes2[1,1].set_title("Estrat. radial — $\\rho(x,x')$")
axes2[1,1].set_xlabel("$\\rho(x,x')$")
axes2[1,1].set_ylabel("Densidade")

axes2[1,2].hist(rho_smc, bins=bins, density=True, alpha=0.85)
axes2[1,2].set_title("Estrat. multicantos — $\\rho(x,x')$")
axes2[1,2].set_xlabel("$\\rho(x,x')$")
axes2[1,2].set_ylabel("Densidade")

fig2.suptitle("Uniforme vs Estratificado (d=10): variação radial e angular", y=0.98, fontsize=14)
fig2.tight_layout()
plt.show()

# ========= (Opcional) Métricas-resumo no console =========
def q(a, p): return float(np.quantile(a, p))
print("\nResumo quantis (d=10):")
for name, arr_r2d, arr_rho in [
    ("Uniforme", r2d_un,  rho_un),
    ("Estrat. radial", r2d_sr, rho_sr),
    ("Estrat. multicantos", r2d_smc, rho_smc),
]:
    print(f"{name:>18s} | r2/d [5,50,95]% = [{q(arr_r2d,0.05):.3f}, {q(arr_r2d,0.50):.3f}, {q(arr_r2d,0.95):.3f}]"
          f" | rho [5,50,95]% = [{q(arr_rho,0.05):.3f}, {q(arr_rho,0.50):.3f}, {q(arr_rho,0.95):.3f}]")




# -*- coding: utf-8 -*-
"""
Variância pontual do GP misto (diagonal do kernel): K(x,x) = Var[f(x)]

Com ρ=1 e σz=σz' temos:
  κ_suave(1, σz, σz) = (2/π) * arcsin( ((π/2) * σz^2) / (1 + (π/2) * σz^2) )
  κ_ang  (1, σz, σz) = α * σz^2 + (1-α)^2 * (σz^2 / 2)

Logo:
  Var[f(x)] = σ_b^2 + σ_v^2 * [ w * κ_suave + (1-w) * κ_ang ]

E σz^2(x) = σ_u^2 * ||x||^2 + σ_a^2.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------- componentes do kernel na diagonal ----------
def kappa_suave_diag(sigma_z2: np.ndarray) -> np.ndarray:
    """
    κ_suave(ρ=1, σz=σz') = (2/π) * arcsin( ( (π/2)*σz^2 ) / (1 + (π/2)*σz^2 ) ).
    """
    a = np.pi / 2.0
    t = (a * sigma_z2) / (1.0 + a * sigma_z2)  # em (0,1)
    return (2.0 / np.pi) * np.arcsin(t)

def kappa_ang_diag(sigma_z2: np.ndarray, alpha: float) -> np.ndarray:
    """
    κ_ang(ρ=1, σz=σz') = α*σz^2 + (1-α)^2 * (σz^2 / 2).
    """
    return alpha * sigma_z2 + 0.5 * (1.0 - alpha)**2 * sigma_z2

def var_pointwise(r: np.ndarray,
                  sigma_a2: float, sigma_u2: float,
                  sigma_b2: float, sigma_v2: float,
                  w: float, alpha: float) -> np.ndarray:
    """
    Var[f(x)] = K(x,x) como função de r = ||x||.

    σz^2 = σ_u^2 * r^2 + σ_a^2
    Var[f(x)] = σ_b^2 + σ_v^2 * [ w * κ_suave_diag(σz^2) + (1-w) * κ_ang_diag(σz^2, α) ]
    """
    sigma_z2 = sigma_u2 * (r**2) + sigma_a2
    suave = kappa_suave_diag(sigma_z2)
    ang   = kappa_ang_diag(sigma_z2, alpha)
    return sigma_b2 + sigma_v2 * (w * suave + (1.0 - w) * ang)

# ---------- parâmetros e eixo ----------
d = 10
Rmax = np.sqrt(d)          # ||x|| máximo em [0,1]^d
r = np.linspace(0.0, Rmax, 400)

# Hiperparâmetros base (ajuste como quiser)
sigma_a2 = 0.5
sigma_u2 = 1.0
sigma_b2 = 0.2
sigma_v2 = 1.0
w_base   = 0.6
alpha_base = 0.3

# ---------- Gráfico 1: curva base ----------
v_base = var_pointwise(r, sigma_a2, sigma_u2, sigma_b2, sigma_v2, w_base, alpha_base)

plt.figure(figsize=(7,5))
plt.plot(r, v_base, label=fr"base: $w={w_base}$, $\alpha={alpha_base}$")
plt.xlabel(r"$\|x\|$")
plt.ylabel(r"$\mathrm{Var}\,[f(x)]=K(x,x)$")
plt.title(r"Variância pontual do GP misto em função de $\|x\|$")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- Gráfico 2: efeito de w (α fixo) ----------
ws = [0.2, 0.5, 0.8]
plt.figure(figsize=(7,5))
for w in ws:
    v = var_pointwise(r, sigma_a2, sigma_u2, sigma_b2, sigma_v2, w, alpha_base)
    plt.plot(r, v, label=fr"$w={w}$, $\alpha={alpha_base}$")
plt.xlabel(r"$\|x\|$")
plt.ylabel(r"$\mathrm{Var}\,[f(x)]$")
plt.title(r"Efeito de $w$ na variância pontual (mistura suave vs angular)")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- Gráfico 3: efeito de α (w fixo) ----------
alphas = [0.1, 0.5, 0.9]
plt.figure(figsize=(7,5))
for a in alphas:
    v = var_pointwise(r, sigma_a2, sigma_u2, sigma_b2, sigma_v2, w_base, a)
    plt.plot(r, v, label=fr"$w={w_base}$, $\alpha={a}$")
plt.xlabel(r"$\|x\|$")
plt.ylabel(r"$\mathrm{Var}\,[f(x)]$")
plt.title(r"Efeito de $\alpha$ na variância pontual (componente angular)")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- Gráfico 4: efeito de σ_u^2 (escala radial) ----------
sigma_u2_list = [0.3, 1.0, 2.0]
plt.figure(figsize=(7,5))
for su2 in sigma_u2_list:
    v = var_pointwise(r, sigma_a2, su2, sigma_b2, sigma_v2, w_base, alpha_base)
    plt.plot(r, v, label=fr"$\sigma_u^2={su2}$")
plt.xlabel(r"$\|x\|$")
plt.ylabel(r"$\mathrm{Var}\,[f(x)]$")
plt.title(r"Efeito de $\sigma_u^2$ (escala radial) na variância pontual")
plt.legend()
plt.tight_layout()
plt.show()

# --------- (opcional) salvar as figuras ---------
# plt.savefig("var_gp_base.png", dpi=160)
# plt.savefig("var_gp_w.png", dpi=160)
# plt.savefig("var_gp_alpha.png", dpi=160)
# plt.savefig("var_gp_sigma_u2.png", dpi=160)


# -*- coding: utf-8 -*-
# Gráfico único: Var[f(x)] = K(x,x) em função de ||x||, com hiperparâmetros fixos.

import numpy as np
import matplotlib.pyplot as plt

# --- componentes do kernel na diagonal (ρ=1, σz=σz') ---
def kappa_suave_diag(sigma_z2: np.ndarray) -> np.ndarray:
    # κ_suave(1, σz, σz) = (2/π) * arcsin( ((π/2)*σz^2) / (1 + (π/2)*σz^2) )
    a = np.pi / 2.0
    t = (a * sigma_z2) / (1.0 + a * sigma_z2)  # em (0,1)
    return (2.0 / np.pi) * np.arcsin(t)

def kappa_ang_diag(sigma_z2: np.ndarray, alpha: float) -> np.ndarray:
    # κ_ang(1, σz, σz) = α*σz^2 + (1-α)^2 * (σz^2 / 2)
    return alpha * sigma_z2 + 0.5 * (1.0 - alpha)**2 * sigma_z2

def var_pointwise(r: np.ndarray,
                  sigma_a2: float, sigma_u2: float,
                  sigma_b2: float, sigma_v2: float,
                  w: float, alpha: float) -> np.ndarray:
    # σz^2 = σ_u^2 * r^2 + σ_a^2
    sigma_z2 = sigma_u2 * (r**2) + sigma_a2
    suave = kappa_suave_diag(sigma_z2)
    ang   = kappa_ang_diag(sigma_z2, alpha)
    return sigma_b2 + sigma_v2 * (w * suave + (1.0 - w) * ang)

# --- parâmetros FIXOS ---
sigma_a2 = 1.0
sigma_u2 = 1.0
sigma_b2 = 1.0
sigma_v2 = 1.0
w        = 0.5
alpha    = 0.5

# --- eixo de ||x|| (use d conforme seu problema; aqui d=10 para [0,1]^d) ---
d = 10
Rmax = np.sqrt(d)                 # ||x|| máximo no hipercubo [0,1]^d
r = np.linspace(0.0, Rmax, 400)   # grade de normas

# --- curva de variância pontual ---
v = var_pointwise(r, sigma_a2, sigma_u2, sigma_b2, sigma_v2, w, alpha)

# --- gráfico único ---
plt.figure(figsize=(7,5))
plt.plot(r, v)
plt.xlabel(r"$\|x\|$")
plt.ylabel(r"$\mathrm{Var}\,[f(x)] = K(x,x)$")
plt.title(r"Variância pontual do GP misto vs $\|x\|$  ( $\sigma_a^2=\sigma_u^2=\sigma_b^2=\sigma_v^2=1$, $w=\alpha=0.5$ )")
plt.tight_layout()
plt.show()