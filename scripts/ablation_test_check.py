#!/usr/bin/env python3
"""Read the small ablated test (test_ablate/<model>/<setting>/*.csv).

For every ablated file: language share, flags, and how many outputs differ from
the unablated output for the same sentence. Needs lid_check.py next to it.
Run on Clariden from thesis-final with fasttext available.
"""
import csv
import glob
import os
import re
import sys

sys.path.insert(0, ".")
import lid_check as L

csv.field_size_limit(10**9)
model = L.load_model()
FLAG_NAMES = ["empty", "extra_note", "repetition", "multiline", "copied_source"]


def read(path):
    rows = L.read_file(path, model)
    return {r["source"]: r for r in rows}


print(f"{'model':8}{'setting':8}{'gen':4}{'abl':4}{'alpha':>6}{'blocks':>14}{'in target':>10}"
      f"{'english':>8}{'ablated lang':>13}{'flags':>6}{'changed':>8}")
shown = []
for base in sorted(glob.glob("test_ablate/*/none/*.csv")):
    name = os.path.basename(base)
    mdl, code = base.split("/")[1], name.split("_")[0]
    base_rows = read(base)
    for path in sorted(glob.glob(f"test_ablate/{mdl}/*/{code}_ablate_*_probe_gap_*.csv")):
        setting = path.split("/")[2]
        match = re.match(r"(\w+)_ablate_(\w+)_probe_gap_L([\d_]+)_a([\d.]+)_", os.path.basename(path))
        gen, axis, blocks, alpha = match.groups()
        if axis != name.split("_")[2]:
            continue
        rows = read(path)
        n = len(rows)
        in_target = sum(r["off_target"] == 0 for r in rows.values())
        english = sum(r["lid"] == "eng_Latn" for r in rows.values())
        ablated = sum(r["lid"] == L.CODES[axis] for r in rows.values())
        flags = sum(any(r[f] for f in FLAG_NAMES) for r in rows.values())
        changed = sum(rows[s]["output"].strip() != base_rows[s]["output"].strip()
                      for s in rows if s in base_rows)
        print(f"{mdl:8}{setting:8}{gen:4}{axis:4}{alpha:>6}{blocks.replace('_', ','):>14}"
              f"{in_target:>8}/{n}{english:>8}{ablated:>13}{flags:>6}{changed:>8}")
        if alpha == "0.5" and gen == "gl":
            worst = max(rows.values(), key=lambda r: (r["off_target"], r["extra_note"], r["repetition"]))
            shown.append((mdl, setting, worst))

print("\nBaselines (no ablation): share in target")
for base in sorted(glob.glob("test_ablate/*/none/*.csv")):
    rows = list(read(base).values())
    print(f"  {base.split('/')[1]:8}{os.path.basename(base).split('_')[0]:4}"
          f"{sum(r['off_target'] == 0 for r in rows)}/{len(rows)}")

print("\nExamples at alpha 0.5, Galician (the output with the most problems)")
for mdl, setting, row in shown:
    print(f"[{mdl} {setting} | {row['lid']}] S: {row['source'][:90]}\n    O: {row['output'][:200]!r}")
