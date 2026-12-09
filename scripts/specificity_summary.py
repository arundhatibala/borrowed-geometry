#!/usr/bin/env python3
"""Summary of the specificity check (spec_runs_scored/) -> specificity_summary.csv.

Per generated language, removed language and alpha: relatedness (same family or not), share in the target
language, COMET-Kiwi change against the baseline on sentences in the target language in both, and the
removed share (|h.v|/||h|| at the last prompt token), so directions can be compared at the dose they remove.
"""
import glob, os, re
import pandas as pd

FAMILY = {"es": "romance", "ca": "romance", "gl": "romance", "de": "germanic", "nl": "germanic", "af": "germanic"}
cols = ["source", "in_target", "comet_kiwi", "removed_share_prompt"]
base = {}
for p in glob.glob("spec_runs_scored/llama/none/*.csv"):
    base[os.path.basename(p)[:2]] = pd.read_csv(p, usecols=lambda c: c in cols).set_index("source")
rows = []
for p in sorted(glob.glob("spec_runs_scored/llama/window/real/*.csv")):
    gen, axis, alpha = re.match(r"(\w\w)_ablate_(\w\w)_.*_a([\d.]+)_t", os.path.basename(p)).groups()
    b = base[gen]
    df = pd.read_csv(p, usecols=lambda c: c in cols).set_index("source").loc[b.index]
    stay = (df["in_target"] == 1) & (b["in_target"] == 1)
    d = (df["comet_kiwi"] - b["comet_kiwi"])[stay]
    rows.append(dict(gen=gen, removed=axis, alpha=float(alpha),
                     relation="related" if FAMILY[gen] == FAMILY[axis] else "unrelated",
                     in_target=df["in_target"].mean(), d_comet_stay=d.mean(), se=d.std(ddof=1) / len(d) ** 0.5,
                     removed_share=df["removed_share_prompt"].mean(), n_stay=int(stay.sum())))
res = pd.DataFrame(rows).sort_values(["gen", "alpha", "relation", "removed"])
res.to_csv("specificity_summary.csv", index=False)
print(res.round(3).to_string(index=False))
