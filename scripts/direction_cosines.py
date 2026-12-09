#!/usr/bin/env python3
"""Cosine between language directions, per model, at the window blocks.

Directions are the contrastive vectors (language reference minus English
reference). Vector index = block + 1. Writes direction_cosines.csv with the mean
cosine over the window blocks and over all layers. Standard library plus numpy.
Run from thesis-final.
"""
import csv
import itertools
import os
import sys

import numpy as np

VECS = {"llama": "references-llama", "apertus": "references-apertus-50", "qwen": "references-qwen"}
WINDOW = {"llama": [27, 28, 29, 30], "apertus": [27, 28, 29, 30], "qwen": [31, 32, 33, 34]}
LANGS = ["es", "ca", "gl", "de", "nl", "af"]
OUT = "direction_cosines.csv"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")

rows = []
for model, folder in VECS.items():
    z = np.load(os.path.join(folder, "contrastive_vectors.npz"))
    v = {l: z[f"v_{l}"] / (np.linalg.norm(z[f"v_{l}"], axis=1, keepdims=True) + 1e-8) for l in LANGS}
    idx = [b + 1 for b in WINDOW[model]]
    for a, b in itertools.combinations(LANGS, 2):
        cos = (v[a] * v[b]).sum(axis=1)
        rows.append({"model": model, "lang_a": a, "lang_b": b,
                     "cos_window": round(float(cos[idx].mean()), 4),
                     "cos_all_layers": round(float(cos.mean()), 4)})
with open(OUT, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(r["model"], r["lang_a"], r["lang_b"], r["cos_window"])
