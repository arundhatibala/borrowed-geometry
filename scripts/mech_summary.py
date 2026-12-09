#!/usr/bin/env python3
"""Summary of the split test (mech_runs_scored/) -> mech_summary.csv, with the verdict rule fixed in METHODOLOGY.md."""
import glob, os, re
import pandas as pd

cols = ["source", "in_target", "comet_kiwi", "removed_share_prompt"]
read = lambda p: pd.read_csv(p, usecols=lambda c: c in cols).set_index("source")
rows = []
for model in ("llama", "apertus", "qwen"):
    base = {os.path.basename(p)[:2]: read(p) for p in glob.glob(f"mech_runs_scored/{model}/none/*.csv")}
    for kind in ("real", "part_shared", "part_specific", "common"):
        for p in sorted(glob.glob(f"mech_runs_scored/{model}/window/{kind}/*.csv")):
            gen, axis, alpha = re.match(r"(\w\w)_ablate_(\w\w)_.*_a([\d.]+)_t", os.path.basename(p)).groups()
            b = base[gen]
            df = read(p).loc[b.index]
            d = df["comet_kiwi"] - b["comet_kiwi"]
            stay = (df["in_target"] == 1) & (b["in_target"] == 1)
            rows.append(dict(model=model, gen=gen, relative=axis, alpha=float(alpha), kind=kind,
                             d_comet_all=d.mean(), se=d.std(ddof=1) / len(d) ** 0.5, d_comet_stay=d[stay].mean(),
                             in_target=df["in_target"].mean(), removed_share=df["removed_share_prompt"].mean()))
res = pd.DataFrame(rows)
res.to_csv("mech_summary.csv", index=False)
t = res.pivot_table(index=["model", "gen", "alpha"], columns="kind", values="d_comet_all")
print(t[["real", "part_shared", "part_specific", "common"]].round(3).to_string())
print("\nin target:")
print(res.pivot_table(index=["model", "gen", "alpha"], columns="kind", values="in_target")[["real", "part_shared", "part_specific", "common"]].round(3).to_string())
print("\nVERDICTS (gl, af; alpha 1.0; COMET change, all sentences)")
for model in ("llama", "apertus", "qwen"):
    for gen in ("gl", "af"):
        r = t.loc[(model, gen, 1.0)]
        sh, sp = r["part_shared"] / r["real"], r["part_specific"] / r["real"]
        verdict = "shared not-English axis" if sh >= 2 / 3 and sp <= 1 / 3 else \
                  "specific to the relative" if sp >= 2 / 3 and sh <= 1 / 3 else "mixed"
        print(f"{model} {gen}: shared {sh:.2f} of real, specific {sp:.2f} of real -> {verdict}")
