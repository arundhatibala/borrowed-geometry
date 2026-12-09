#!/bin/bash
# Pilot: shared-versus-unique direction test. 50 layer-selection sentences, window layers.
# Modes: unique (part of the axis direction orthogonal to the generated language's) and
# target (the generated language's own direction). The full-direction runs already exist
# in test_dose. Usage: MODEL=llama bash run_modes_pilot.sh   (inside uenv)
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
M=${MODEL:-llama}
case $M in
 llama) ID=meta-llama/Llama-3.1-8B-Instruct; REV="--revision 0e9e39f249a16976918f6564b8830bc894c89659"; VEC=references-llama; WIN="27 28 29 30";;
 apertus) ID=swiss-ai/Apertus-8B-Instruct-2509; REV="--revision b946d40447b2b597999b9c86d44bee0b452c919f"; VEC=references-apertus-50; WIN="27 28 29 30";;
 qwen) ID=Qwen/Qwen3-8B; REV=""; VEC=references-qwen; WIN="31 32 33 34";;
esac
for spec in gl:galician:es es:spanish:gl af:afrikaans:nl nl:dutch:af; do
 IFS=: read -r c n a <<< "$spec"
 case $M in llama) F=translations/llama/translations_${c}_llama-3.1-8b_scored.csv;;
  apertus) F=translations/apertus/translations_${n}_apertus-8b-instruct-2509.csv;;
  qwen) F=translations/qwen/translations_${n}_qwen3-8b.csv;; esac
 for mode in unique target; do
  for al in 0.2 0.4 0.5; do
   ls test_modes/$M/$mode/${c}_ablate_${a}_probe_gap_mode${mode}_L*_a${al}_t0.0.csv >/dev/null 2>&1 && continue
   python ablation_chat.py --model $ID $REV --source_lang $c --axis_lang $a --condition probe_gap --axis_mode $mode --alpha $al --layers $WIN --vecs_npz $VEC/contrastive_vectors.npz --input_csv $F --sentence_list splits/layer_selection.csv --n 50 --output_dir test_modes/$M/$mode || echo "FAILED $M $c $mode $al"
  done
 done
done
echo ALL_DONE
