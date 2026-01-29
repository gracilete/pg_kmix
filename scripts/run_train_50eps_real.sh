#!/usr/bin/env bash
set -euo pipefail

PY="gp_function_rep_real.py"
OUTDIR="./resultados_final/real50"
EPOCHS=50

N_ANCHORS=500
BATCH_REST=256
LR=1e-3
LR_EPS=1e-3
KMEANS_ITERS=8
TEST_FRAC=0.10
SEED=0

mkdir -p "$OUTDIR"

run_case () {
  local TAG="$1"
  local DATASET="$2"
  local NTOTAL="$3"
  local ANCHORS="$4"

  echo
  echo "=============================="
  echo "Case=$TAG dataset=$DATASET n_total=$NTOTAL test_frac=$TEST_FRAC anchors=$ANCHORS seed=$SEED"
  echo "=============================="

  python "$PY" \
    --dataset "$DATASET" \
    --n_total "$NTOTAL" \
    --test_frac "$TEST_FRAC" \
    --N "$N_ANCHORS" \
    --anchors "$ANCHORS" \
    --kmeans_iters "$KMEANS_ITERS" \
    --epochs "$EPOCHS" \
    --batch_rest "$BATCH_REST" \
    --lr "$LR" --lr_eps "$LR_EPS" \
    --seed_split "$SEED" \
    --prior_on 1 \
    --out_json "${OUTDIR}/${TAG}.json"
}

# YearPredictionMSD completo (I=90), variando só n_total (estilo simulação)
run_case "R1_year_full_10k" "yearpredictionmsd" 10000 "kmeans"
run_case "R2_year_full_20k" "yearpredictionmsd" 20000 "kmeans"
run_case "R3_year_full_50k" "yearpredictionmsd" 50000 "kmeans"

# Superconductivity completo (I=81), usando tudo (opcional)
run_case "S1_super_full_all" "superconduct" 21263 "kmeans"
