#!/usr/bin/env python3
import os, glob, json, argparse
import pandas as pd

def safe_get(d, keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def infer_case_id(fname):
    base = os.path.basename(fname)
    return base.split("_")[0]  # "C8" de "C8_sy1_....json"

def infer_kernel_from_path(path, js):
    # 1) tente pelo w salvo no JSON (params_map.w)
    w = safe_get(js, ["params_map", "w"], None)
    if w is not None:
        # w próximo de 0/1 => degenerado
        if abs(float(w) - 0.0) < 1e-6:
            return "K_angular (w=0)"
        if abs(float(w) - 1.0) < 1e-6:
            return "K_suave (w=1)"
        return "K_mix (w livre)"

    # 2) fallback pelo caminho/nome da pasta/arquivo
    p = path.lower()
    if "w0" in p:
        return "K_angular (w=0)"
    if "w1" in p:
        return "K_suave (w=1)"
    return "K_mix (w livre)"

def build_row(js, path):
    case = safe_get(js, ["case"], None) or infer_case_id(path)
    kernel = infer_kernel_from_path(path, js)

    # métricas (no seu JSON: "metrics": {...})
    mae  = safe_get(js, ["metrics", "MAE"], None)
    mse  = safe_get(js, ["metrics", "MSE"], None)
    rmse = safe_get(js, ["metrics", "RMSE"], None)
    mese = safe_get(js, ["metrics", "MESE"], None)
    sdese= safe_get(js, ["metrics", "SDESE"], None)

    # tempos (no seu JSON: "times": {...})
    t_train = safe_get(js, ["times", "train_s"], None)
    t_pred  = safe_get(js, ["times", "pred_s"], None)
    t_total = safe_get(js, ["times", "total_s"], None)

    # early stopping (no seu JSON: "earlystop": {...})
    best_ep  = safe_get(js, ["earlystop", "best_epoch"], None)
    best_nll = safe_get(js, ["earlystop", "best_val_nll"], None)  # <- minúsculo no seu JSON

    # parâmetros MAP (no seu JSON: "params_map": {...})
    sigma_b = safe_get(js, ["params_map", "sigma_b"], None)
    sigma_v = safe_get(js, ["params_map", "sigma_v"], None)
    sigma_u = safe_get(js, ["params_map", "sigma_u"], None)
    sigma_a = safe_get(js, ["params_map", "sigma_a"], None)
    alpha   = safe_get(js, ["params_map", "alpha"], None)
    w       = safe_get(js, ["params_map", "w"], None)

    # nugget: no seu JSON existe top-level sigma_eps (dp)
    sigma_eps = safe_get(js, ["sigma_eps"], None)
    sigma_eps2 = None
    if sigma_eps is not None:
        sigma_eps2 = float(sigma_eps) ** 2

    return {
        "Cenário": case,
        "Kernel": kernel,
        "best_ep": best_ep,
        "best_val_nll": best_nll,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MESE": mese,
        "SDESE": sdese,
        "train_s": t_train,
        "pred_s": t_pred,
        "total_s": t_total,
        "sigma_b": sigma_b,
        "sigma_v": sigma_v,
        "sigma_u": sigma_u,
        "sigma_a": sigma_a,
        "alpha": alpha,
        "w": w,
        "sigma_eps_dp": sigma_eps,
        "sigma_eps2": sigma_eps2,
        "arquivo": os.path.basename(path),
        "pasta": os.path.basename(os.path.dirname(path)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True,
                    help="pastas com JSONs (ex: resultados_treino resultados_treino_w0 resultados_treino_w1)")
    ap.add_argument("--pattern", default="C*_sy*_ES_*.json", help="glob dos JSONs")
    ap.add_argument("--out_long", default="tabela_kernels_long.tex", help="LaTeX long (um kernel por linha)")
    ap.add_argument("--out_wide", default="tabela_kernels_wide.tex", help="LaTeX wide (um cenário por linha)")
    args = ap.parse_args()

    all_files = []
    for d in args.dirs:
        search = os.path.join(d, args.pattern)
        all_files += sorted(glob.glob(search))

    if not all_files:
        print("ERRO: não encontrei JSONs.")
        print("CWD =", os.getcwd())
        for d in args.dirs:
            print(" - dir:", d, "existe?", os.path.isdir(d))
            if os.path.isdir(d):
                print("   exemplo arquivos:", sorted(os.listdir(d))[:10])
        return

    rows = []
    for fp in all_files:
        js = load_json(fp)
        rows.append(build_row(js, fp))

    df = pd.DataFrame(rows)

    # ordena
    df["Cenário"] = pd.Categorical(df["Cenário"], categories=sorted(df["Cenário"].unique()), ordered=True)
    kernel_order = ["K_mix (w livre)", "K_suave (w=1)", "K_angular (w=0)"]
    df["Kernel"] = pd.Categorical(df["Kernel"], categories=kernel_order, ordered=True)
    df = df.sort_values(["Cenário", "Kernel"])

    # --- tabela LONG (uma linha por kernel) ---
    cols_long = ["Cenário","Kernel","best_ep","best_val_nll","RMSE","MAE","MESE","total_s","sigma_eps2","w"]
    df_long = df[cols_long].copy()

    latex_long = df_long.to_latex(
        index=False, escape=False,
        float_format="%.6f"
    )
    with open(args.out_long, "w", encoding="utf-8") as f:
        f.write(latex_long)

    # --- tabela WIDE (um cenário por linha, RMSE por kernel) ---
    df_wide = df.pivot_table(index="Cenário", columns="Kernel", values="RMSE", aggfunc="first")
    df_wide = df_wide.reset_index()

    latex_wide = df_wide.to_latex(index=False, escape=False, float_format="%.6f")
    with open(args.out_wide, "w", encoding="utf-8") as f:
        f.write(latex_wide)

    print("[OK] Li", len(df), "arquivos.")
    print("[OK] Salvei:")
    print(" -", args.out_long)
    print(" -", args.out_wide)

if __name__ == "__main__":
    main()
