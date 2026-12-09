#!/bin/bash
# Baseline translations for the candidate Slavic family (ru, uk, be), 200 reference-set sentences.
# Uses only splits/reference.csv, so the evaluation and layer-selection sets are untouched.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
IN=translations/llama/translations_gl_llama-3.1-8b_scored.csv   # holds every shared English sentence
for M in llama apertus qwen; do
 case $M in
 llama) ID=meta-llama/Llama-3.1-8B-Instruct; REV="--revision 0e9e39f249a16976918f6564b8830bc894c89659";;
 apertus) ID=swiss-ai/Apertus-8B-Instruct-2509; REV="--revision b946d40447b2b597999b9c86d44bee0b452c919f";;
 qwen) ID=Qwen/Qwen3-8B; REV="";;
 esac
 for c in ru uk be; do
  ls slavic_baseline/$M/${c}_ablate_${c}_none_*.csv >/dev/null 2>&1 && continue
  python ablation_chat.py --model $ID $REV --source_lang $c --axis_lang $c --condition none --alpha 0.0 \
    --input_csv $IN --sentence_list splits/reference.csv --n 200 --batch_size 32 --output_dir slavic_baseline/$M || echo "FAILED $M $c"
 done
done
echo ALL_DONE
