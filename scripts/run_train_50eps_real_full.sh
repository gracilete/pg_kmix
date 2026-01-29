#!/usr/bin/env bash
set -euo pipefail

PY="gp_function_rep_real.py"
OUTDIR="./resultados_final/real50_year_full"
mkdir -p "$OUTDIR"

# FULL do YearPredictionMSD
N_TOTAL=515345
TEST_FRAC=0.10
SEED_SPLIT=0

# Treino
EPOCHS=50
BATCH_REST=256
LR=1e-3
LR_EPS=1e-3
PRIOR_ON=1
KMEANS_ITERS=8

# --------- grade de N (âncoras) ----------
N_LIST=(1000 1500 2000 2500 3000 3500 4000 4500 5000)

run_case () {
  local CASE="$1"
  local N="$2"
  local ANCHORS="$3"   # first | kmeans

  echo
  echo "=================================================="
  echo "CASE=$CASE | dataset=yearpredictionmsd | n_total=$N_TOTAL | test_frac=$TEST_FRAC"
  echo "N=$N | anchors=$ANCHORS | epochs=$EPOCHS | seed_split=$SEED_SPLIT"
  echo "out_json=$OUTDIR/${CASE}.json"
  echo "=================================================="

  python "$PY" \
    --dataset yearpredictionmsd \
    --n_total "$N_TOTAL" \
    --test_frac "$TEST_FRAC" \
    --seed_split "$SEED_SPLIT" \
    --N "$N" \
    --anchors "$ANCHORS" \
    --kmeans_iters "$KMEANS_ITERS" \
    --epochs "$EPOCHS" \
    --batch_rest "$BATCH_REST" \
    --lr "$LR" --lr_eps "$LR_EPS" \
    --prior_on "$PRIOR_ON" \
    --out_json "$OUTDIR/${CASE}.json"
}

# Recomendo anchors=first no FULL (kmeans tende a ser muito caro nesse tamanho)
for N in "${N_LIST[@]}"; do
  run_case "YEAR_FULL_10pct_N${N}_first" "$N" "first"
done

echo
echo "[OK] Finalizado. JSONs em: $OUTDIR"