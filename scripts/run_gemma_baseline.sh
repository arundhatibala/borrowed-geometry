#!/bin/bash
# Gemma 3 12B instruction-tuned: baseline check on 200 reference-set sentences, all nine languages,
# then language ID and COMET-Kiwi with negative controls. Evaluation set untouched. Run from thesis-final.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
until grep -q DOWNLOAD_DONE logs/gemma3_download.out; do sleep 30; done
IN=translations/llama/translations_gl_llama-3.1-8b_scored.csv
for c in es ca gl de nl af ru uk be; do
  ls gemma_baseline/gemma3/${c}_ablate_${c}_none_*.csv >/dev/null 2>&1 && continue
  HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache python ablation_chat.py --model google/gemma-3-12b-it \
    --revision 96b6f1eccf38110c56df3a15bffe176da04bfd80 --source_lang $c --axis_lang $c --condition none --alpha 0.0 \
    --input_csv $IN --sentence_list splits/reference.csv --n 200 --batch_size 32 --output_dir gemma_baseline/gemma3 || echo "FAILED $c"
done
CHECK_DIR=gemma_baseline CHECK_OUT=gemma_lid.csv HF_HUB_OFFLINE=1 python slavic_lid.py
CHECK_DIR=gemma_baseline CHECK_OUT=gemma_comet.csv HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache python slavic_comet.py
echo GEMMA_CHECK_DONE
