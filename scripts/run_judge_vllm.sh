#!/bin/bash
# Serve our own judge model with vLLM on one GPU, judge the 1,019 full-run outputs in judge_full/ against it,
# then stop the server. Run from thesis-final as a Slurm job under account a0272:
#   sbatch --account=a0272 --partition=normal --time=02:00:00 --nodes=1 --ntasks=1 --gpus-per-node=1 \
#          --job-name=judgevllm --output=logs/judgevllm_%j.out run_judge_vllm.sh
# First choice google/gemma-4-31B-it (the judge of the saved-translation check); if the server does not start
# (the container's vLLM may not know Gemma 4), falls back to google/gemma-3-12b-it, which wrote none of the sampled outputs.
# judge_full/judge_output.jsonl is resumable but refuses to mix judge models: it must not hold rows of another model.
set -uo pipefail
cd ~/thesis-final
export PYTHONUNBUFFERED=1
for MODEL in google/gemma-4-31B-it google/gemma-3-12b-it; do
  echo "=== trying judge model $MODEL"
  srun --ntasks=1 --environment=$HOME/thesis-final/env_vllm_judge.toml bash -lc "
    cd $HOME/thesis-final
    export HF_HOME=$SCRATCH/hf_cache HF_HUB_OFFLINE=1 JUDGE_API_KEY=none VLLM_WORKER_MULTIPROC_METHOD=spawn
    python -c 'import vllm; print(\"vllm\", vllm.__version__)'
    python -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name $MODEL --port 8000 \
        --max-model-len 4096 --gpu-memory-utilization 0.85 > logs/vllm_server_\$SLURM_JOB_ID.log 2>&1 &
    SERVER=\$!
    for i in \$(seq 1 120); do
      python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)\" > /dev/null 2>&1 && break
      kill -0 \$SERVER 2>/dev/null || { echo SERVER_DIED; exit 3; }
      sleep 10
    done
    python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)\" > /dev/null 2>&1 || { echo SERVER_NOT_READY; kill \$SERVER; exit 3; }
    echo SERVER_UP $MODEL
    python lid_judge.py judge --dir judge_full --model $MODEL --api-base http://127.0.0.1:8000/v1 --max-tokens 120
    RC=\$?
    kill \$SERVER; wait \$SERVER 2>/dev/null
    exit \$RC
  " && { echo JUDGE_DONE $MODEL; exit 0; }
  echo "judge with $MODEL did not finish"
done
echo JUDGE_FAILED
exit 1
