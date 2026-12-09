#!/bin/bash
# Score the Gemma 3 full-run files only, 4 shards on 4 GPUs (debug partition, <= 1.5 h; resumable: rerun if it stops).
set -uo pipefail
cd ~/thesis-final
source ~/code/venv_thesis/bin/activate
command -v python >/dev/null || { echo "NO PYTHON: submit with --wrap='uenv run pytorch/v2.8.0:v1 -- bash ./run_score_gemma.sh'"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ONLY_MODEL=gemma3
for g in 0 1 2 3; do
  ( python score_full.py lid $g 4 || { echo "FAILED lid $g"; exit 1; }
    CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache python score_full.py comet $g 4 || echo "FAILED comet $g" ) &
done
wait
n=$(find full_runs_scored/gemma3 -name "*.csv" 2>/dev/null | wc -l); [ "$n" = 410 ] && echo ALL_DONE gemma scoring || { echo "INCOMPLETE gemma scoring: $n of 410 files"; exit 1; }
