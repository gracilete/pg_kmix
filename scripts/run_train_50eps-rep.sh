#!/usr/bin/env bash
set -euo pipefail

TRAIN_PY="gp_function_rep.py"
OUTDIR="./resultados_final/baseline50/C1_reps"
DATADIR="./dados_simulados"

EPOCHS=50
SEED_FIT=0

# parâmetros do treino
N_ANCHORS=500
BATCH_REST=256
LR=1e-3
LR_EPS=1e-3

SIGMA_EPS_MODE="train"
SIGMA_EPS_INIT="sim_rule"
NUGGET_FRAC=0.04

mkdir -p "$OUTDIR"

C="C1"
NTR=9000
SX=1001

for SY in $(seq 1 20); do
  DATA="${DATADIR}/${C}_VECCH_withNUG_Ctr_uniform_n10000_d20_N0500_k500_sx${SX}_sy${SY}.pt"

  if [ ! -f "$DATA" ]; then
    echo "ERRO: arquivo não existe: $DATA" >&2
    exit 1
  fi

  OUTJSON="${OUTDIR}/${C}_sx${SX}_sy${SY}_trainEps.json"

  echo
  echo "=============================="
  echo "Treinando ${C} | sx=${SX} sy=${SY} | epochs=${EPOCHS} | N=${N_ANCHORS} | batch_rest=${BATCH_REST}"
  echo "data_pt=$DATA"
  echo "n_train=$NTR"
  echo "out_json=$OUTJSON"
  echo "=============================="

  python "$TRAIN_PY" \
    --data_pt "$DATA" \
    --N "$N_ANCHORS" \
    --n_train "$NTR" \
    --epochs "$EPOCHS" \
    --batch_rest "$BATCH_REST" \
    --lr "$LR" --lr_eps "$LR_EPS" \
    --sigma_eps_mode "$SIGMA_EPS_MODE" \
    --sigma_eps_init "$SIGMA_EPS_INIT" --nugget_frac "$NUGGET_FRAC" \
    --param_init pt \
    --anchors kmeans \
    --prior_on 1 \
    --seed_fit "$SEED_FIT" \
    --out_json "$OUTJSON"
done

echo
echo "[OK] Finalizado: ${C} replicações sy=1..20 | epochs=${EPOCHS}"
