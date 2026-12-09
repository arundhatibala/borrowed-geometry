#!/usr/bin/env python3
"""Language check on the dose (real ablation) and control (random) test outputs.

One row per file: share in the target language, English, the ablated language,
flagged outputs. Writes test_lid_summary.csv. Needs lid_check.py next to it.
Run on Clariden from thesis-final.
"""
import csv
import glob
import os
import re
import sys

sys.path.insert(0, ".")
import lid_check as L

csv.field_size_limit(10**9)
OUT = "test_lid_summary.csv"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
model = L.load_model()
FLAGS = ["empty", "extra_note", "repetition", "multiline", "copied_source"]
rows = []
for kind, folder, tag in [("real", "test_dose", "probe_gap"), ("control", "test_control", "random_matched0")]:
    for path in sorted(glob.glob(f"{folder}/*/*/*_{tag}_L*.csv")):
        mdl = path.split("/")[1]
        gen, axis, alpha = re.match(rf"(\w+)_ablate_(\w+?)_{tag}_L[\d_]+_a([\d.]+)_", os.path.basename(path)).groups()
        data = L.read_file(path, model)
        n = len(data)
        rows.append({
            "model": mdl, "kind": kind, "gen": gen, "axis": axis, "alpha": float(alpha), "n": n,
            "in_target": sum(r["off_target"] == 0 for r in data),
            "english": sum(r["lid"] == "eng_Latn" for r in data),
            "ablated_lang": sum(r["lid"] == L.CODES[axis] for r in data),
            "flagged": sum(any(r[f] for f in FLAGS) for r in data)})
        print(rows[-1], flush=True)
with open(OUT, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("saved", OUT, len(rows))
