#!/bin/bash
# One Slurm array task per model (0=llama 1=apertus 2=qwen). Run from thesis-final:
#   sbatch --account=a0272 --array=0-2 --gres=gpu:1 --time=04:00:00 --wrap="uenv run pytorch/v2.8.0:v1 -- bash ./run_flores.sh"
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
M=(llama apertus qwen)
python flores_mt.py --model ${M[$SLURM_ARRAY_TASK_ID]} --data_dir $SCRATCH/benchmarks/flores_plus/devtest --out_dir flores_results
