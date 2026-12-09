#!/bin/bash
# After run_slavic_translate.sh finishes: score, build references, select layers (each model). Run inside uenv.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
until grep -q ALL_DONE logs/slavic_tr.out; do sleep 30; done
grep -q FAILED logs/slavic_tr.out && { echo "translation failures, stopping"; exit 1; }
python slavic_score.py || { echo "SCORING FAILED"; exit 1; }
for m in llama apertus qwen; do python build_slavic_refs.py --model $m || echo "REFS FAILED $m"; done
for m in llama apertus qwen; do python layer_selection_slavic.py --model $m || echo "LAYERS FAILED $m"; done
echo CHAIN_DONE
