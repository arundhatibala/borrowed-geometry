#!/bin/bash
# Remaining Slavic steps after the interrupted chain: Qwen references, then layer selection for all models.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
python build_slavic_refs.py --model qwen || echo "REFS FAILED qwen"
for m in llama apertus qwen; do python layer_selection_slavic.py --model $m || echo "LAYERS FAILED $m"; done
echo REST_DONE
