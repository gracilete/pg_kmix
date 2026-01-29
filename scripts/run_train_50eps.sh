#!/usr/bin/env bash
set -euo pipefail

TRAIN_PY="gp_function_rep.py"
OUTDIR="./resultados_final/baseline50"
DATADIR="./dados_simulados"

EPOCHS=50
SEED_FIT=0

# parâmetros do treino (iguais ao bash anterior)
N_ANCHORS=500
BATCH_REST=256
LR=1e-3
LR_EPS=1e-3

SIGMA_EPS_MODE="train"
SIGMA_EPS_INIT="sim_rule"
NUGGET_FRAC=0.04

mkdir -p "$OUTDIR"

get_ntrain() {
  case "$1" in
    C1|C2) echo 9000 ;;
    C3|C4) echo 18000 ;;
    C5|C6|C7|C8) echo 45000 ;;
    *) echo "ERRO: caso desconhecido: $1" >&2; exit 1 ;;
  esac
}

get_datafile() {
  case "$1" in
    C1) echo "${DATADIR}/C1_VECCH_withNUG_Ctr_uniform_n10000_d20_N0500_k500_sx1001_sy1.pt" ;;
    C2) echo "${DATADIR}/C2_VECCH_withNUG_Ctr_uniform_n10000_d80_N0500_k500_sx222_sy1.pt" ;;
    C3) echo "${DATADIR}/C3_VECCH_withNUG_Ctr_uniform_n20000_d20_N0500_k500_sx111_sy1.pt" ;;
    C4) echo "${DATADIR}/C4_VECCH_withNUG_Ctr_uniform_n20000_d80_N0500_k500_sx222_sy1.pt" ;;
    C5) echo "${DATADIR}/C5_VECCH_withNUG_Ctr_uniform_n50000_d20_N0500_k500_sx111_sy1.pt" ;;
    C6) echo "${DATADIR}/C6_VECCH_withNUG_Ctr_uniform_n50000_d80_N0500_k500_sx222_sy1.pt" ;;
    C7) echo "${DATADIR}/C7_VECCH_withNUG_Ctr_stratified_n50000_d20_N0500_k500_sx111_sy1.pt" ;;
    C8) echo "${DATADIR}/C8_VECCH_withNUG_Ctr_stratified_n50000_d80_N0500_k500_sx222_sy1.pt" ;;
    *) echo "ERRO: caso desconhecido: $1" >&2; exit 1 ;;
  esac
}

if [ ! -f "$TRAIN_PY" ]; then
  echo "ERRO: '$TRAIN_PY' não encontrado em: $(pwd)" >&2
  exit 1
fi

CASES="C1 C2 C3 C4 C5 C6 C7 C8"

for C in $CASES; do
  NTR="$(get_ntrain "$C")"
  DATA="$(get_datafile "$C")"

  if [ ! -f "$DATA" ]; then
    echo "ERRO: arquivo de dados não existe para $C: $DATA" >&2
    exit 1
  fi

  echo
  echo "=============================="
  echo "Treinando $C | epochs=$EPOCHS | N=$N_ANCHORS | batch_rest=$BATCH_REST"
  echo "data_pt=$DATA"
  echo "n_train=$NTR"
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
    --out_json "${OUTDIR}/${C}_sy1_trainEps.json"
done

echo
echo "[OK] Finalizado: epochs=${EPOCHS}"