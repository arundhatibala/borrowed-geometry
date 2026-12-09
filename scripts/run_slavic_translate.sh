#!/bin/bash
# Baseline translations (ru, uk, be) of the whole reference set (815) and the layer-selection set (500).
# The evaluation set is not touched. Run from thesis-final inside uenv; writes slavic_tr/<model>/<set>/.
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
 for set in "reference 815" "layer_selection 500"; do
  read -r S N <<< "$set"
  for c in ru uk be; do
   ls slavic_tr/$M/$S/${c}_ablate_${c}_none_*.csv >/dev/null 2>&1 && continue
   python ablation_chat.py --model $ID $REV --source_lang $c --axis_lang $c --condition none --alpha 0.0 \
     --input_csv $IN --sentence_list splits/$S.csv --n $N --batch_size 32 --output_dir slavic_tr/$M/$S || echo "FAILED $M $S $c"
  done
 done
done
echo ALL_DONE
