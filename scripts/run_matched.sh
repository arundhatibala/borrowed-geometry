#!/bin/bash
# Amount-matched specificity check (design fixed 2026-12-07, before any result).
# Same sentences, layers and alphas as run_specificity.sh (Llama, blocks 27-30, 500 layer-selection sentences,
# alpha 0.6 and 1.0). At each block the SAME amount alpha*(h.v_relative) that ablating the relative removes is
# subtracted along another-family language's direction (made orthogonal to v_relative), or along a random
# direction (draw 0). Pairs (generated:relative): gl:es af:nl es:gl nl:af. 32 files. 4 GPUs. Resumable.
set -uo pipefail
cd ~/thesis-final
source ~/code/venv_thesis/bin/activate
command -v python >/dev/null || { echo "NO PYTHON: submit with --wrap='uenv run pytorch/v2.8.0:v1 -- bash ./run_matched.sh'"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
# regression of the changed generator: 32 sentences must equal the saved full run
CUDA_VISIBLE_DEVICES=0 N=32 OUT=test_merge_om bash ./run_reg_merge.sh
grep -q . <(find test_merge_om -name "*.csv") && OUT=test_merge_om python reg_compare.py | grep -q REGRESSION_OK || { echo "FAILED regression"; exit 1; }
echo REGRESSION_OK
BASE="--model meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 --vecs_npz references-llama/contrastive_vectors.npz --input_csv translations/llama/translations_gl_llama-3.1-8b_scored.csv --sentence_list splits/layer_selection.csv --n 500 --batch_size 32 --layers 27 28 29 30"
OUT=spec_runs/llama/window
group() {  # gpu, generated, relative, other languages...
  local g=$1 c=$2 v=$3; shift 3
  export CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache
  for al in 0.6 1.0; do
    for o in "$@"; do
      ls $OUT/other/${c}_ablate_${v}_other_matched${o}_L*_a${al}_t0.0.csv >/dev/null 2>&1 && continue
      python ablation_chat.py $BASE --source_lang $c --axis_lang $v --condition other_matched --other_lang $o --alpha $al --output_dir $OUT/other || echo "FAILED $c $v $o $al"
    done
    ls $OUT/random0/${c}_ablate_${v}_random_matched0_L*_a${al}_t0.0.csv >/dev/null 2>&1 && continue
    python ablation_chat.py $BASE --source_lang $c --axis_lang $v --condition random_matched --control_draw 0 --alpha $al --output_dir $OUT/random0 || echo "FAILED $c $v random $al"
  done
}
group 0 gl es de nl af &
group 1 af nl es ca gl &
group 2 es gl de nl af &
group 3 nl af es ca gl &
wait
echo GENERATION_DONE
for g in 0 1 2 3; do
  ( RUNS=spec_runs python score_full.py lid $g 4 || { echo "FAILED lid $g"; exit 1; }
    RUNS=spec_runs CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache python score_full.py comet $g 4 || echo "FAILED comet $g" ) &
done
wait
python matched_summary.py
n=$(find spec_runs_scored/llama/window/other spec_runs_scored/llama/window/random0 -name "*.csv" 2>/dev/null | wc -l)
[ "$n" = 32 ] && echo ALL_DONE matched || { echo "INCOMPLETE matched: $n of 32 files"; exit 1; }
