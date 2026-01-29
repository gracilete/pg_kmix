import glob, re
import torch
import pandas as pd
import numpy as np

pattern = "./dados_simulados/C1_VECCH_withNUG_Ctr_uniform_n10000_d20_N0500_k500_sx1001_sy*.pt"
files = sorted(glob.glob(pattern), key=lambda s: int(re.search(r"_sy(\d+)\.pt$", s).group(1)))

rows = []
Kbar_ref = None
sig_ref = None
sx_ref = None

for f in files:
    d = torch.load(f, map_location="cpu", weights_only=False)
    meta = d.get("meta", {})
    y = d["y_all"].view(-1).to(torch.float64)

    sx = int(meta.get("seed_x", -1))
    sy = int(meta.get("seed_y", -1))
    sig_eps = float(meta.get("sigma_eps", float("nan")))
    sim_t = float(meta.get("sim_time_s", float("nan")))
    tot_t = float(meta.get("total_time_s", float("nan")))

    # estatísticas de y
    y_mean = float(y.mean().item())
    y_sd = float(y.std(unbiased=False).item())
    y_min = float(y.min().item())
    y_max = float(y.max().item())

    qs = torch.tensor([0.25, 0.5, 0.75], dtype=y.dtype, device=y.device)
    q25, q50, q75 = [float(v) for v in torch.quantile(y, qs).tolist()]

    #q25, q50, q75 = [float(v) for v in torch.quantile(y, torch.tensor([0.25,0.5,0.75])).tolist()]

    # se você salvou Kbar no meta (recomendado), pega; senão fica sem
    Kbar = meta.get("Kbar_diag_mean", None)
    if Kbar is not None:
        Kbar = float(Kbar)

    rows.append([sx, sy, sig_eps, sim_t, tot_t, y_mean, y_sd, y_min, y_max, q25, q50, q75, f.split("/")[-1]])

df = pd.DataFrame(
    rows,
    columns=["seed_x","seed_y","sigma_eps","sim_time_s","total_time_s",
             "y_mean","y_sd","y_min","y_max","y_q25","y_q50","y_q75","file"]
)

print(df[["seed_y","sim_time_s","y_mean","y_sd","y_q25","y_q50","y_q75"]])

print("\nResumo (tempo):")
print(df[["sim_time_s","total_time_s"]].describe())

print("\nResumo (y):")
print(df[["y_mean","y_sd","y_min","y_max"]].describe())

# tabela para apêndice (sem colunas redundantes)
df_out = df[["seed_y","sim_time_s","y_mean","y_sd","y_q25","y_q50","y_q75","file"]]
latex = df_out.to_latex(index=False, float_format="%.4f")
with open("tabela_replicacoes_C1.tex", "w") as fp:
    fp.write(latex)

print("\nSalvo: tabela_replicacoes_C1.tex")
