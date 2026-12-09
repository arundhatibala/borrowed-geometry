#!/bin/bash
# Gemma 3 12B: everything needed before ablation, same rules as Llama, Apertus and Qwen.
#  1. baseline translations of the reference (815) and layer-selection (500) sets, six languages
#  2. COMET-Kiwi scoring -> translations/gemma3/
#  3. reference directions (50 at >= 0.85, seed 42) -> references-gemma3/
#  4. layer selection (common setting) and the window setting -> layer_selection_v2/gemma3*.json
# Evaluation set untouched. Run from thesis-final inside uenv. Each step skips work already done.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
IN=translations/llama/translations_gl_llama-3.1-8b_scored.csv   # holds every shared English sentence
for set in "reference 815" "layer_selection 500"; do
  read -r S N <<< "$set"
  for c in es ca gl de nl af; do
    ls gemma_tr/gemma/$S/${c}_ablate_${c}_none_*.csv >/dev/null 2>&1 && continue
    python ablation_chat.py --model google/gemma-3-12b-it --revision 96b6f1eccf38110c56df3a15bffe176da04bfd80 \
      --source_lang $c --axis_lang $c --condition none --alpha 0.0 \
      --input_csv $IN --sentence_list splits/$S.csv --n $N --batch_size 32 --output_dir gemma_tr/gemma/$S || { echo "FAILED translate $S $c"; exit 1; }
  done
done
echo TRANSLATE_DONE
[ -d translations/gemma3 ] || python gemma_prepare.py || { echo "FAILED prepare"; exit 1; }
[ -f references-gemma3/contrastive_vectors.npz ] || python build_gemma_refs.py || { echo "FAILED refs"; exit 1; }
[ -f layer_selection_v2/gemma3.json ] || python layer_selection.py --model gemma3 || { echo "FAILED layer selection"; exit 1; }
[ -f layer_selection_v2/gemma3_window.json ] || python layer_window.py --model gemma3 || { echo "FAILED window"; exit 1; }
echo GEMMA_BUILD_DONE
