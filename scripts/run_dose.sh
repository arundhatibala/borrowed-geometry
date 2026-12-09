#!/bin/bash
# Dose test: 50 layer-selection sentences, window setting, extra alphas. Run from thesis-final.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
mkdir -p test_dose
for m in llama apertus qwen; do mkdir -p test_dose/$m/window; cp -rn test_ablate/$m/none test_dose/$m/; cp -n test_ablate/$m/window/* test_dose/$m/window/; done
for M in llama apertus qwen; do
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
  for al in 0.25 0.75 1.0; do
   ls test_dose/$M/window/${c}_ablate_${a}_probe_gap_L*_a${al}_t0.0.csv >/dev/null 2>&1 && continue
   python ablation_chat.py --model $ID $REV --source_lang $c --axis_lang $a --condition probe_gap --alpha $al --layers $WIN --vecs_npz $VEC/contrastive_vectors.npz --input_csv $F --sentence_list splits/layer_selection.csv --n 50 --output_dir test_dose/$M/window || echo "FAILED $M $c $al"
  done
 done
done
echo ALL_DONE
