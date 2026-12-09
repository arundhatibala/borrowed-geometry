#!/bin/bash
# Score the Slavic runs and the new mirror files (others are already scored and skipped). Array 0-3, 4 GPUs each.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
TASK=${SLURM_ARRAY_TASK_ID:?}
for g in 0 1 2 3; do
  s=$((TASK * 4 + g))
  ( for R in full_runs slavic_runs; do
      RUNS=$R python score_full.py lid $s 16 || { echo "FAILED lid $R $s"; exit 1; }
      RUNS=$R CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache python score_full.py comet $s 16 || echo "FAILED comet $R $s"
    done ) &
done
wait
echo ALL_DONE task $TASK
