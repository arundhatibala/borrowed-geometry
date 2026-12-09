#!/bin/bash
# Qwen Slavic references, Slavic layer selection (reported only) and direction cosines. Run from thesis-final in uenv.
set -uo pipefail
source ~/code/venv_thesis/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf_cache
[ -f references-slavic-qwen/contrastive_vectors.npz ] || python build_slavic_refs.py --model qwen || { echo "FAILED refs qwen"; exit 1; }
for m in llama apertus qwen; do [ -f layer_selection_v2/${m}_slavic.json ] || python layer_selection_slavic.py --model $m || echo "LAYERS FAILED $m"; done
python - <<'PY'
import numpy as np
unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
for m, blocks in (("llama", [27, 28, 29, 30]), ("apertus", [27, 28, 29, 30]), ("qwen", [31, 32, 33, 34])):
    z = np.load(f"references-slavic-{m}/contrastive_vectors.npz")
    for a, b in (("be", "ru"), ("be", "uk"), ("uk", "ru")):
        c = float(np.mean([unit(z["v_" + a])[k + 1] @ unit(z["v_" + b])[k + 1] for k in blocks]))
        print(f"COSINE {m} {a}-{b} {c:.4f}")
PY
echo PREP_DONE
