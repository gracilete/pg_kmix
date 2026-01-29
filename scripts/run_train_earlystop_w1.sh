#!/usr/bin/env bash
set -euo pipefail

# -------------------------
# Config
# -------------------------
TRAIN_PY="gp_function_rep_es_wfix.py"   # <- python com suporte a w fixo
OUTDIR="./resultados_final/w1"
DATADIR="./dados_simulados"

# dados/treino
N_ANCHORS=500
BATCH_REST=256
LR=1e-3
LR_EPS=1e-3
SEED_FIT=0

# early stopping (MESMO protocolo do K_mix)
MAX_EPOCHS=300
EVAL_EVERY=1
PATIENCE=10
MIN_DELTA=1e-3
VAL_FRAC=0.10

# nugget / init
SIGMA_EPS_MODE="train"
SIGMA_EPS_INIT="sim_rule"
NUGGET_FRAC=0.04
PARAM_INIT="pt"
ANCHORS="kmeans"
PRIOR_ON=1
CENTER_X=1

# -------------------------
# w fixo (função SUAVE)
# -------------------------
W_MODE="fix_value"
W_VALUE="1"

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
  echo "Treinando $C | EarlyStopping (teto ${MAX_EPOCHS} épocas) | w FIXO = ${W_VALUE}"
  echo "data_pt=$DATA"
  echo "n_train=$NTR | N=$N_ANCHORS | batch_rest=$BATCH_REST"
  echo "val_frac=$VAL_FRAC | eval_every=$EVAL_EVERY | patience=$PATIENCE | min_delta=$MIN_DELTA"
  echo "anchors=$ANCHORS | sigma_eps_mode=$SIGMA_EPS_MODE | sigma_eps_init=$SIGMA_EPS_INIT"
  echo "=============================="

  python "$TRAIN_PY" \
    --data_pt "$DATA" \
    --N "$N_ANCHORS" \
    --n_train "$NTR" \
    --max_epochs "$MAX_EPOCHS" \
    --eval_every "$EVAL_EVERY" \
    --patience "$PATIENCE" \
    --min_delta "$MIN_DELTA" \
    --val_frac "$VAL_FRAC" \
    --batch_rest "$BATCH_REST" \
    --lr "$LR" --lr_eps "$LR_EPS" \
    --sigma_eps_mode "$SIGMA_EPS_MODE" \
    --sigma_eps_init "$SIGMA_EPS_INIT" --nugget_frac "$NUGGET_FRAC" \
    --param_init "$PARAM_INIT" \
    --anchors "$ANCHORS" \
    --center_x "$CENTER_X" \
    --prior_on "$PRIOR_ON" \
    --seed_fit "$SEED_FIT" \
    --w_mode "$W_MODE" \
    --w_value "$W_VALUE" \
    --out_json "${OUTDIR}/${C}_sy1_ES_w${W_VALUE}_max${MAX_EPOCHS}_pat${PATIENCE}_vf${VAL_FRAC}.json"
done

echo
echo "[OK] Finalizado: EarlyStopping (teto ${MAX_EPOCHS} épocas) | w FIXO = ${W_VALUE}"