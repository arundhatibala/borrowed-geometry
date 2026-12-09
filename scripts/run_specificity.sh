#!/bin/bash
# Specificity check (design fixed 2026-12-07, before any result): is the damage specific to the related language,
# or does removing ANY language direction hurt the low-resource language?
# Llama, window blocks 27-30, the 500 layer-selection sentences (evaluation set untouched), alpha 0.6 and 1.0.
# Generated gl, af, es, nl; removed: every other-family language and the related ones (18 directions).
# Also runs the merged-generator regression test first. 4 GPUs, one direction group each. Resumable.
set -uo pipefail
cd ~/thesis-final
source ~/code/venv_thesis/bin/activate
command -v python >/dev/null || { echo "NO PYTHON: submit with --wrap='uenv run pytorch/v2.8.0:v1 -- bash ./run_specificity.sh'"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
HF_HOME=$SCRATCH/hf_cache CUDA_VISIBLE_DEVICES=0 bash ./run_reg_merge.sh || echo "FAILED regression"
BASE="--model meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 --vecs_npz references-llama/contrastive_vectors.npz --input_csv translations/llama/translations_gl_llama-3.1-8b_scored.csv --sentence_list splits/layer_selection.csv --n 500 --batch_size 32"
group() {  # gpu, generated language, removed languages (first one names the baseline file)
  local g=$1 c=$2; shift 2
  export CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache
  ls spec_runs/llama/none/${c}_ablate_*_none_*.csv >/dev/null 2>&1 || \
    python ablation_chat.py $BASE --source_lang $c --axis_lang $1 --condition none --alpha 0.0 --output_dir spec_runs/llama/none || echo "FAILED baseline $c"
  for a in "$@"; do
    for al in 0.6 1.0; do
      ls spec_runs/llama/window/real/${c}_ablate_${a}_probe_gap_L*_a${al}_t0.0.csv >/dev/null 2>&1 && continue
      python ablation_chat.py $BASE --source_lang $c --axis_lang $a --condition probe_gap --alpha $al --layers 27 28 29 30 --output_dir spec_runs/llama/window/real || echo "FAILED $c $a $al"
    done
  done
}
group 0 gl es ca de nl af &
group 1 af nl de es ca gl &
group 2 es gl de nl af &
group 3 nl af es ca gl &
wait
echo GENERATION_DONE
for g in 0 1 2 3; do
  ( RUNS=spec_runs python score_full.py lid $g 4 || { echo "FAILED lid $g"; exit 1; }
    RUNS=spec_runs CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache python score_full.py comet $g 4 || echo "FAILED comet $g" ) &
done
wait
python specificity_summary.py
n=$(find spec_runs_scored -name "*.csv" 2>/dev/null | wc -l); [ "$n" = 40 ] && echo ALL_DONE specificity || { echo "INCOMPLETE specificity: $n of 40 files"; exit 1; }
