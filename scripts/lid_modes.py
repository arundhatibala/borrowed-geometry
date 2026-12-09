#!/usr/bin/env python3
"""Language check for the mode pilot (test_modes). Run WITHOUT HF_HOME set (fastText model in the default cache)."""
import csv, glob, os, re, sys
sys.path.insert(0, ".")
import lid_check as L
csv.field_size_limit(10**9)
OUT = "test_modes_lid.csv"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
model = L.load_model()
M = os.environ.get("MODEL", "llama")
rows = []
for path in sorted(glob.glob(f"test_modes/{M}/*/*.csv")):
    gen, axis, mode, alpha = re.match(r"(\w+)_ablate_(\w+)_probe_gap_mode(\w+?)_L[\d_]+_a([\d.]+)_", os.path.basename(path)).groups()
    data = L.read_file(path, model)
    rows.append(dict(model=M, gen=gen, axis=axis, mode=mode, alpha=float(alpha),
                     in_target=sum(r["off_target"] == 0 for r in data), n=len(data)))
with open(OUT, "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("saved", OUT, len(rows))
