#!/bin/bash
# Mirror directions (added 2026-12-07): generate Spanish / remove Catalan, generate Dutch / remove German.
# Copy of run_full.sh with those two directions. Array 0-9: (model, setting) x direction.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache

N=${N:-2000}; BATCH=${BATCH:-32}; OUT=${OUT:-full_runs}
ALPHAS=${ALPHAS:-"0.2 0.4 0.6 0.8 1.0"}; DRAWS=${DRAWS:-"0 1 2"}
TASK=${SLURM_ARRAY_TASK_ID:-${TASK:?set TASK or SLURM_ARRAY_TASK_ID}}

SETTINGS=("llama window" "llama common" "apertus window" "apertus common" "qwen window" "gemma3 window" "gemma3 common")
DIRECTIONS=("es:spanish:ca" "nl:dutch:de")
IFS=' ' read -r M SETTING <<< "${SETTINGS[$((TASK / 2))]}"
IFS=: read -r c n a <<< "${DIRECTIONS[$((TASK % 2))]}"

case $M in
 llama) ID=meta-llama/Llama-3.1-8B-Instruct; REV="--revision 0e9e39f249a16976918f6564b8830bc894c89659"; VEC=references-llama
        WINDOW="27 28 29 30"; COMMON="26 27 28 29"; F=translations/llama/translations_${c}_llama-3.1-8b_scored.csv;;
 apertus) ID=swiss-ai/Apertus-8B-Instruct-2509; REV="--revision b946d40447b2b597999b9c86d44bee0b452c919f"; VEC=references-apertus-50
        WINDOW="27 28 29 30"; COMMON="30"; F=translations/apertus/translations_${n}_apertus-8b-instruct-2509.csv;;
 qwen) ID=Qwen/Qwen3-8B; REV=""; VEC=references-qwen
        WINDOW="31 32 33 34"; COMMON="31 32 33 34"; F=translations/qwen/translations_${n}_qwen3-8b.csv;;
 gemma3) ID=google/gemma-3-12b-it; REV="--revision 96b6f1eccf38110c56df3a15bffe176da04bfd80"; VEC=references-gemma3
        WINDOW="43 44 45 46"; COMMON="41"; F=translations/llama/translations_gl_llama-3.1-8b_scored.csv;;
esac
[ "$SETTING" = window ] && LAYERS=$WINDOW || LAYERS=$COMMON

COMMON_ARGS="--model $ID $REV --source_lang $c --axis_lang $a --vecs_npz $VEC/contrastive_vectors.npz --input_csv $F --sentence_list splits/evaluation.csv --n $N --batch_size $BATCH"
echo "task $TASK: $M $SETTING generate $c, remove $a, layers $LAYERS"

run() {  # condition alpha draw-or-empty outdir pattern
  local cond=$1 al=$2 draw=$3 dir=$4 pat=$5
  mkdir -p $dir
  ls $dir/$pat >/dev/null 2>&1 && return 0
  python ablation_chat.py $COMMON_ARGS --condition $cond --alpha $al ${draw:+--control_draw $draw} ${LAYERS:+--layers $LAYERS} --output_dir $dir \
    || echo "FAILED $M $SETTING $c $cond $al $draw"
}

if [ "$SETTING" = window ]; then   # baseline once per model and direction
  mkdir -p $OUT/$M/none
  ls $OUT/$M/none/${c}_ablate_${a}_none_*.csv >/dev/null 2>&1 || \
    python ablation_chat.py $COMMON_ARGS --condition none --alpha 0.0 --output_dir $OUT/$M/none || echo "FAILED baseline $M $c"
fi
for al in $ALPHAS; do
  run probe_gap $al "" $OUT/$M/$SETTING/real "${c}_ablate_${a}_probe_gap_L*_a${al}_t0.0.csv"
  for d in $DRAWS; do
    run random_matched $al $d $OUT/$M/$SETTING/random$d "${c}_ablate_${a}_random_matched${d}_L*_a${al}_t0.0.csv"
  done
done
echo ALL_DONE task $TASK
