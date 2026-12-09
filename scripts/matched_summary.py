#!/usr/bin/env python3
"""Amount-matched specificity check -> matched_summary.csv: for each generated language and alpha, the damage from
removing the relative (real), and from the same amount subtracted along another-family language directions (mean and
range of three) or a random direction. COMET-Kiwi change against baseline on stayed outputs, and in-target share."""
import glob, os, re
import pandas as pd

cols = ["source", "in_target", "comet_kiwi"]
read = lambda p: pd.read_csv(p, usecols=cols).set_index("source")
base = {os.path.basename(p)[:2]: read(p) for p in glob.glob("spec_runs_scored/llama/none/*.csv")}
REL = {"gl": "es", "af": "nl", "es": "gl", "nl": "af"}
rows = []
for kind in ("real", "other", "random0"):
    for p in sorted(glob.glob(f"spec_runs_scored/llama/window/{kind}/*.csv")):
        gen, axis, alpha = re.match(r"(\w\w)_ablate_(\w\w)_.*_a([\d.]+)_t", os.path.basename(p)).groups()
        if axis != REL.get(gen):
            continue
        other = re.search(r"other_matched(\w\w)_", p)
        b = base[gen]
        df = read(p).loc[b.index]
        stay = (df["in_target"] == 1) & (b["in_target"] == 1)
        d = (df["comet_kiwi"] - b["comet_kiwi"])[stay]
        rows.append(dict(gen=gen, relative=axis, alpha=float(alpha), kind={"random0": "random"}.get(kind, kind),
                         along=other.group(1) if other else (axis if kind == "real" else "random"),
                         d_comet_stay=d.mean(), se=d.std(ddof=1) / len(d) ** 0.5, in_target=df["in_target"].mean(),
                         d_comet_all=(df["comet_kiwi"] - b["comet_kiwi"]).mean()))
res = pd.DataFrame(rows).sort_values(["gen", "alpha", "kind", "along"])
res.to_csv("matched_summary.csv", index=False)
print(res.round(3).to_string(index=False))
