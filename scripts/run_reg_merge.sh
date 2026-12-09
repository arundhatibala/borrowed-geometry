#!/bin/bash
# 16 sentences, Llama window layers: baseline, real ablation, random control with the merged ablation_chat.py.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
A="--model meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 --source_lang gl --axis_lang es --vecs_npz references-llama/contrastive_vectors.npz --input_csv translations/llama/translations_gl_llama-3.1-8b_scored.csv --sentence_list splits/evaluation.csv --n ${N:-16} --batch_size 32"
python ablation_chat.py $A --condition none --alpha 0.0 --output_dir ${OUT:-test_merge}/none
python ablation_chat.py $A --condition probe_gap --alpha 0.6 --layers 27 28 29 30 --output_dir ${OUT:-test_merge}/real
python ablation_chat.py $A --condition random_matched --alpha 0.6 --control_draw 0 --layers 27 28 29 30 --output_dir ${OUT:-test_merge}/random0
python reg_compare.py
