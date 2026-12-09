#!/bin/bash
# Slavic ablation on the held-out evaluation sentences. Array 0-17: 3 models x 6 directions. Resumable.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
OUT=slavic_runs
TASK=${SLURM_ARRAY_TASK_ID:?}
MODELS=(llama apertus qwen); DIRECTIONS=("be:ru" "ru:be" "be:uk" "uk:be" "uk:ru" "ru:uk")
M=${MODELS[$((TASK / 6))]}; IFS=: read -r c a <<< "${DIRECTIONS[$((TASK % 6))]}"
case $M in
 llama) ID="meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659"; L="27 28 29 30";;
 apertus) ID="swiss-ai/Apertus-8B-Instruct-2509 --revision b946d40447b2b597999b9c86d44bee0b452c919f"; L="27 28 29 30";;
 qwen) ID="Qwen/Qwen3-8B"; L="31 32 33 34";;
esac
A="--model $ID --source_lang $c --axis_lang $a --vecs_npz references-slavic-$M/contrastive_vectors.npz --input_csv translations/llama/translations_gl_llama-3.1-8b_scored.csv --sentence_list splits/evaluation.csv --n 2000 --batch_size 32"
echo "task $TASK: $M generate $c, remove $a, layers $L"
run() {  # folder pattern args...
  local d=$OUT/$M/$1 pat=$2; shift 2
  mkdir -p $d
  ls $d/$pat >/dev/null 2>&1 && return 0
  python ablation_chat.py $A --output_dir $d "$@" || echo "FAILED $M $c $a $*"
}
run none "${c}_ablate_${a}_none_*.csv" --condition none --alpha 0.0
for al in 0.2 0.4 0.6 0.8 1.0; do
  run window/real "${c}_ablate_${a}_probe_gap_L*_a${al}_t0.0.csv" --condition probe_gap --alpha $al --layers $L
  for r in 0 1 2; do
    run window/random$r "${c}_ablate_${a}_random_matched${r}_L*_a${al}_t0.0.csv" --condition random_matched --control_draw $r --alpha $al --layers $L
  done
done
echo ALL_DONE task $TASK
