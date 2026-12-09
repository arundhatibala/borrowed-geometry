#!/usr/bin/env python3
"""Summary of the scored full run (full_runs_scored/) -> full_runs_summary.csv.

One row per model, setting, direction (generate gen, remove axis), alpha and condition (real, random0-2).
Against the baseline of the same model and direction, paired by sentence:
  in_target       share of outputs in the target language (fastText)
  d_comet_all     mean COMET-Kiwi change, all outputs
  d_comet_stay    mean COMET-Kiwi change on sentences in the target language in both baseline and ablated output
  se_stay         its standard error
  removed_share   mean |h.v|/||h|| at the last prompt token (logged by the generator)
Also writes the baselines (alpha 0) with their in-target share and COMET. Refuses to overwrite.
"""
import glob, os, re, sys
import pandas as pd

OUT = "full_runs_summary.csv"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
files = sorted(glob.glob("full_runs_scored/*/none/*.csv") + glob.glob("full_runs_scored/*/*/*/*.csv"))
print(len(files), "files")
base = {}
rows = []
for p in files:
    parts = p.split("/")
    model = parts[1]
    gen, axis = re.match(r"(\w\w)_ablate_(\w\w)_", os.path.basename(p)).groups()
    df = pd.read_csv(p, usecols=lambda c: c in {"source", "in_target", "comet_kiwi", "removed_share_prompt"})
    if len(df) != 2000 or df["comet_kiwi"].isna().any() or df["source"].nunique() != 2000:
        sys.exit(f"{p}: incomplete")
    if parts[2] == "none":
        base[(model, gen, axis)] = df.set_index("source")
        rows.append(dict(model=model, setting="none", gen=gen, axis=axis, alpha=0.0, condition="baseline",
                         in_target=df["in_target"].mean(), comet=df["comet_kiwi"].mean()))
for p in files:
    parts = p.split("/")
    if parts[2] == "none":
        continue
    model, setting, cond = parts[1], parts[2], parts[3]
    gen, axis, alpha = re.match(r"(\w\w)_ablate_(\w\w)_.*_a([\d.]+)_t", os.path.basename(p)).groups()
    b = base[(model, gen, axis)]
    df = pd.read_csv(p, usecols=lambda c: c in {"source", "in_target", "comet_kiwi", "removed_share_prompt"}).set_index("source").loc[b.index]
    d = df["comet_kiwi"] - b["comet_kiwi"]
    stay = (df["in_target"] == 1) & (b["in_target"] == 1)
    rows.append(dict(model=model, setting=setting, gen=gen, axis=axis, alpha=float(alpha), condition=cond,
                     in_target=df["in_target"].mean(), comet=df["comet_kiwi"].mean(),
                     d_comet_all=d.mean(), se_all=d.std(ddof=1) / len(d) ** 0.5, d_comet_stay=d[stay].mean(),
                     se_stay=d[stay].std(ddof=1) / stay.sum() ** 0.5, n_stay=int(stay.sum()),
                     removed_share=df["removed_share_prompt"].mean()))
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print("saved", OUT, len(out))
