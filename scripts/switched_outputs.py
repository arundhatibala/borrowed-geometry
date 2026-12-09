#!/usr/bin/env python3
"""Where do outputs go when they leave the target language? -> switched_outputs.csv, switched_examples.csv.

From full_runs_scored/ (fastText label per output). One row per model, setting, direction, alpha, condition
(real / random): number of outputs, number off target, and the share of the off-target ones by label:
English, the removed (related) language, other. Also the same for baselines. Refuses to overwrite.
Examples: up to 3 off-target outputs per model, direction (alpha 0.6 and 1.0, real) for reading.
"""
import glob, os, re, sys
import pandas as pd

OUT = "switched_outputs.csv"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
rows, ex = [], []
for p in sorted(glob.glob("full_runs_scored/*/none/*.csv") + glob.glob("full_runs_scored/*/*/*/*.csv")):
    parts = p.split("/")
    model = parts[1]
    setting = parts[2]
    cond = "baseline" if setting == "none" else ("real" if parts[3] == "real" else "random")
    gen, axis = re.match(r"(\w\w)_ablate_(\w\w)_", os.path.basename(p)).groups()
    alpha = 0.0 if setting == "none" else float(re.search(r"_a([\d.]+)_t", p).group(1))
    df = pd.read_csv(p, usecols=["source", "generated", "lid", "in_target", "empty"])
    off = df[(df["in_target"] == 0)]
    nonempty = off[off["empty"] == 0]
    lab = nonempty["lid"].astype(str)
    related = {"es": "spa_Latn", "ca": "cat_Latn", "gl": "glg_Latn", "de": "deu_Latn", "nl": "nld_Latn", "af": "afr_Latn"}[axis]
    rows.append(dict(model=model, setting=setting, gen=gen, axis=axis, alpha=alpha, condition=cond, n=len(df),
                     off_target=len(off), empty=int(off["empty"].sum()),
                     english=int((lab == "eng_Latn").sum()), related=int((lab == related).sum()),
                     other=int(((lab != "eng_Latn") & (lab != related)).sum())))
    if cond == "real" and alpha in (0.6, 1.0) and len(nonempty):
        for _, r in nonempty.head(3).iterrows():
            ex.append(dict(model=model, setting=setting, gen=gen, axis=axis, alpha=alpha, lid=r["lid"],
                           source=r["source"], output=str(r["generated"])[:300]))
pd.DataFrame(rows).to_csv(OUT, index=False)
pd.DataFrame(ex).to_csv("switched_examples.csv", index=False)
print("saved", OUT, len(rows), "rows;", len(ex), "examples")
