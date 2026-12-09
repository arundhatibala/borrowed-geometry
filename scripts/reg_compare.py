#!/usr/bin/env python3
"""Regression check for the merged generator: rerun 16 sentences and compare with the saved full-run rows."""
import glob, os, sys
import pandas as pd
bad = 0
for new in sorted(glob.glob(os.environ.get("OUT", "test_merge") + "/*/*.csv")):
    name = new.split("/")[-1]; kind = new.split("/")[-2]
    old = glob.glob(f"full_runs/llama/{kind}/{name}") or glob.glob(f"full_runs/llama/*/{kind}/{name}")
    if not old:
        print("NO OLD FILE", new); bad += 1; continue
    a = pd.read_csv(new); b = pd.read_csv(old[0]).head(len(a))
    same = (a["generated"].fillna("").values == b["generated"].fillna("").values)
    print(f"{kind:10s} {name[:60]}: {same.mean():.2f} identical outputs of {len(a)}")
    if "removed_share_prompt" in a and "removed_share_prompt" in b:
        print("            max |removed_share diff|", float((a["removed_share_prompt"] - b["removed_share_prompt"]).abs().max()))
    bad += int(same.mean() < 1.0)
print("REGRESSION_OK" if bad == 0 else "REGRESSION_DIFFERENCES")
