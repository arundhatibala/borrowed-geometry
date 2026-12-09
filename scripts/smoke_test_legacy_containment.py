"""Quick sanity check: does Stage 3's containment math produce sane numbers
on the legacy Apertus data in legacy_final_outputs/, without reformatting it
into the Stage 3 per-sentence file layout (no node hours spent, no re-run).

Maps legacy fields onto Stage 3's expected shapes:
    - contrastive_vectors.npz "english"/"<lang>" (raw means)  -> en_ref, v_lang_<lang> (diff)
    - hidden_states_<lang>.npz "generation_hidden"            -> translation_hidden

Only covers the "translation" condition (that's what generation_hidden is);
there's no legacy equivalent of the "reading" condition wired up here.

Usage:
    python scripts/smoke_test_legacy_containment.py [lr_lang] [hr_lang]
    python scripts/smoke_test_legacy_containment.py gl pt
"""

import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from flores_pipeline.analysis.containment_metric import _drift, _containment_per_layer

LEGACY_DIR = os.path.join(REPO_ROOT, "legacy_final_outputs")
REFS_PATH = os.path.join(
    LEGACY_DIR, "references_apertus-8b-instruct-2509", "contrastive_vectors.npz"
)
HIDDEN_DIR = os.path.join(LEGACY_DIR, "hidden_states", "apertus")


def load_legacy_refs():
    data = np.load(REFS_PATH)
    en_ref = data["english"]
    v_lang = {k: data[k] - en_ref for k in data.files if k != "english"}
    return en_ref, v_lang


def load_legacy_translation_hidden(lang):
    path = os.path.join(HIDDEN_DIR, f"hidden_states_{lang}.npz")
    data = np.load(path)
    return data["generation_hidden"]  # [n_sentences, n_layers, dim]


def main():
    lr_lang = sys.argv[1] if len(sys.argv) > 1 else "gl"
    hr_lang = sys.argv[2] if len(sys.argv) > 2 else "pt"

    en_ref, v_lang = load_legacy_refs()
    v_lr, v_hr = v_lang[lr_lang], v_lang[hr_lang]

    h_lr = load_legacy_translation_hidden(lr_lang)
    h_hr = load_legacy_translation_hidden(hr_lang)

    r_lr = _drift(h_lr, en_ref)
    r_hr = _drift(h_hr, en_ref)

    containment_lr_to_hr = _containment_per_layer(r_lr, v_hr)
    containment_hr_to_lr = _containment_per_layer(r_hr, v_lr)
    asymmetry = containment_lr_to_hr - containment_hr_to_lr

    print(f"pair: {lr_lang} (LR) <-> {hr_lang} (HR), condition=translation, n_layers={len(asymmetry)}")
    print(f"{'layer':>5}  {'C(LR->HR)':>10}  {'C(HR->LR)':>10}  {'asymmetry':>10}")
    for l in range(len(asymmetry)):
        print(f"{l:5d}  {containment_lr_to_hr[l]:10.4f}  {containment_hr_to_lr[l]:10.4f}  {asymmetry[l]:10.4f}")

    n_nan = int(np.isnan(asymmetry).sum())
    if n_nan:
        print(f"\nWARNING: {n_nan}/{len(asymmetry)} layers had a zero/near-zero denominator (NaN asymmetry).")


if __name__ == "__main__":
    main()
