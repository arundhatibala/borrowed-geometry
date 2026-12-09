#!/usr/bin/env python3
"""Window layer setting (primary), from layer_selection_v2/<model>_projections.csv.

Rule (fixed 2026-12-02): the four pair curves (gl-es, gl-ca, af-nl, af-de), each divided by its own
maximum, averaged; the 4 neighbouring hidden-state indices with the highest mean; final index excluded;
block = index - 1. Candidates are the second half of the indices, as in layer_selection.py.
--check reruns the rule on Llama, Apertus and Qwen and compares with the windows already in use.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

PAIRS = [("gl", "es"), ("gl", "ca"), ("af", "nl"), ("af", "de")]
IN_USE = {"llama": [27, 28, 29, 30], "apertus": [27, 28, 29, 30], "qwen": [31, 32, 33, 34]}


def window(model, width=4, folder="layer_selection_v2"):
    df = pd.read_csv(os.path.join(folder, f"{model}_projections.csv"))
    curves = []
    for src, axis in PAIRS:
        c = df[(df.source_lang == src) & (df.axis_lang == axis)].sort_values("layer")["mean_abs_proj"].to_numpy()
        curves.append(c / c.max())
    mean = np.mean(curves, axis=0)
    n_blocks = len(mean) - 1
    starts = range(n_blocks // 2, n_blocks - width + 1)          # last window ends at n_blocks - 1 (final excluded)
    scores = {s: float(mean[s:s + width].mean()) for s in starts}
    best = max(scores, key=scores.get)
    idx = list(range(best, best + width))
    return idx, [i - 1 for i in idx], mean


p = argparse.ArgumentParser()
p.add_argument("--model")
p.add_argument("--check", action="store_true")
a = p.parse_args()
if a.check:
    ok = True
    for m, blocks in IN_USE.items():
        _, b, _ = window(m)
        print(m, "rule gives blocks", b, "in use", blocks, "MATCH" if b == blocks else "DIFFERENT")
        ok &= b == blocks
    sys.exit(0 if ok else 1)
idx, blocks, mean = window(a.model)
out = os.path.join("layer_selection_v2", f"{a.model}_window.json")
if os.path.exists(out):
    sys.exit(f"{out} exists")
json.dump({"model": a.model, "hidden_state_indices": idx, "blocks_to_ablate": blocks,
           "mean_normalised_curve": [round(float(x), 4) for x in mean]}, open(out, "w"), indent=2)
print("WINDOW", a.model, "indices", idx, "blocks", blocks)
