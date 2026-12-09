#!/bin/bash
# Mechanism tests (design fixed 2026-12-07): token readout + split of the real removal into shared and specific parts.
# 500 layer-selection sentences, window blocks, Llama/Apertus/Qwen, pairs gl:es af:nl es:gl nl:af, alpha 0.6 1.0.
# 4 GPUs, one pair each. Resumable.
set -uo pipefail
cd ~/thesis-final
source ~/code/venv_thesis/bin/activate
command -v python >/dev/null || { echo "NO PYTHON: submit with --wrap='uenv run pytorch/v2.8.0:v1 -- bash ./run_mechanism.sh'"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
if [ ! -d test_merge_split ]; then
  CUDA_VISIBLE_DEVICES=0 N=32 OUT=test_merge_split bash ./run_reg_merge.sh
fi
OUT=test_merge_split python reg_compare.py | grep -q REGRESSION_OK || { echo "FAILED regression"; exit 1; }
echo REGRESSION_OK
i=0
for m in llama apertus qwen; do
  [ -f token_readout_$m.csv ] || CUDA_VISIBLE_DEVICES=$i HF_HOME=$SCRATCH/hf_cache python token_readout.py $m &
  i=$((i+1))
done
wait
group() {  # gpu generated relative
  local g=$1 c=$2 v=$3
  export CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache
  for m in llama apertus qwen; do
    case $m in
      llama) ID="meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659"; VEC=references-llama; L="27 28 29 30";;
      apertus) ID="swiss-ai/Apertus-8B-Instruct-2509 --revision b946d40447b2b597999b9c86d44bee0b452c919f"; VEC=references-apertus-50; L="27 28 29 30";;
      qwen) ID="Qwen/Qwen3-8B"; VEC=references-qwen; L="31 32 33 34";;
    esac
    A="--model $ID --source_lang $c --axis_lang $v --vecs_npz $VEC/contrastive_vectors.npz --input_csv translations/llama/translations_gl_llama-3.1-8b_scored.csv --sentence_list splits/layer_selection.csv --n 500 --batch_size 32"
    D=mech_runs/$m
    ls $D/none/${c}_ablate_${v}_none_*.csv >/dev/null 2>&1 || python ablation_chat.py $A --condition none --alpha 0.0 --output_dir $D/none || echo "FAILED $m $c baseline"
    for al in 0.6 1.0; do
      run() {  # folder pattern args...
        local f=$1 pat=$2; shift 2
        ls $D/window/$f/$pat >/dev/null 2>&1 && return 0
        python ablation_chat.py $A --alpha $al --layers $L --output_dir $D/window/$f "$@" || echo "FAILED $m $c $f $al"
      }
      run real "${c}_ablate_${v}_probe_gap_L*_a${al}_t0.0.csv" --condition probe_gap
      run part_shared "${c}_ablate_${v}_part_shared_L*_a${al}_t0.0.csv" --condition part_shared
      run part_specific "${c}_ablate_${v}_part_specific_L*_a${al}_t0.0.csv" --condition part_specific
      run common "${c}_ablate_${v}_probe_gap_modecommon_L*_a${al}_t0.0.csv" --condition probe_gap --axis_mode common
    done
  done
}
group 0 gl es &
group 1 af nl &
group 2 es gl &
group 3 nl af &
wait
echo GENERATION_DONE
for g in 0 1 2 3; do
  ( RUNS=mech_runs python score_full.py lid $g 4 || { echo "FAILED lid $g"; exit 1; }
    RUNS=mech_runs CUDA_VISIBLE_DEVICES=$g HF_HOME=$SCRATCH/hf_cache python score_full.py comet $g 4 || echo "FAILED comet $g" ) &
done
wait
python mech_summary.py
n=$(find mech_runs_scored -name "*.csv" 2>/dev/null | wc -l); t=$(ls token_readout_{llama,apertus,qwen}.csv 2>/dev/null | wc -l)
[ "$n" = 108 ] && [ "$t" = 3 ] && echo ALL_DONE mechanism || { echo "INCOMPLETE mechanism: $n of 108 files, $t of 3 readouts"; exit 1; }
