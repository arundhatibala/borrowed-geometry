#!/bin/bash
# Score the full run. Slurm array 0..9; each task runs 4 shards in parallel, one per GPU (40 shards in all).
# Language ID first (no HF_HOME), then COMET-Kiwi (HF_HOME on scratch). Run from thesis-final inside uenv.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
TASK=${SLURM_ARRAY_TASK_ID:-0}; NSHARDS=40
for g in 0 1 2 3; do
  s=$((TASK * 4 + g))
  ( python score_full.py lid $s $NSHARDS || { echo "FAILED lid $s"; exit 1; }
    CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache python score_full.py comet $s $NSHARDS || echo "FAILED comet $s" ) &
done
wait
echo ALL_DONE task $TASK
