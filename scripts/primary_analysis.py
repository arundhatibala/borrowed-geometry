#!/usr/bin/env python3
"""Pre-specified primary analysis (METHODOLOGY.md section 7) -> primary_results.csv.

Change in COMET-Kiwi from alpha = 0, ALL sentences, paired by sentence.
A(alpha) = change(generating the higher-resource language) - change(generating the lower-resource language),
positive when the lower-resource language is hurt more. Pairs that were run in both directions:
es/gl, nl/af (main), ca/gl, de/af (middle language).
Test: two-sided sign-flip permutation on the per-sentence differences (10,000 flips, seed 42);
Holm correction across the four pairs within each model, layer setting and alpha.
Gemma 3 was added after the plan was written and is reported as an extension.
"""
import glob, re
import numpy as np
import pandas as pd

PAIRS = [("es", "gl"), ("nl", "af"), ("ca", "gl"), ("de", "af")]   # (higher, lower)
rng = np.random.default_rng(42)
SIGNS = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(10000, 2000))


def read(pattern):
    files = glob.glob(pattern)
    if len(files) != 1:
        raise SystemExit(f"{pattern}: {len(files)} files")
    return pd.read_csv(files[0], usecols=["source", "comet_kiwi"]).set_index("source")["comet_kiwi"]


rows = []
for model in ("llama", "apertus", "qwen", "gemma3"):
    settings = ["window"] + ([] if model == "qwen" else ["common"])
    base = {}
    for setting in settings:
        for alpha in ("0.2", "0.4", "0.6", "0.8", "1.0"):
            block = []
            for high, low in PAIRS:
                change = {}
                for gen, axis in ((high, low), (low, high)):
                    b = base.setdefault((gen, axis), read(f"full_runs_scored/{model}/none/{gen}_ablate_{axis}_none_*.csv"))
                    x = read(f"full_runs_scored/{model}/{setting}/real/{gen}_ablate_{axis}_probe_gap_L*_a{alpha}_t0.0.csv")
                    change[gen] = x.loc[b.index] - b
                order = change[high].index
                d = (change[high] - change[low].loc[order]).to_numpy(dtype=np.float32)
                null = SIGNS @ d / len(d)
                p = (1 + int(np.sum(np.abs(null) >= abs(d.mean()) - 1e-12))) / (1 + len(null))
                block.append(dict(model=model, setting=setting, alpha=float(alpha), higher=high, lower=low,
                                  change_higher=float(change[high].mean()), change_lower=float(change[low].mean()),
                                  A=float(d.mean()), p=p, n=len(d)))
            running = 0.0
            for rank, row in enumerate(sorted(block, key=lambda r: r["p"])):        # Holm step-down
                running = max(running, min(1.0, (len(block) - rank) * row["p"]))
                row["p_holm"] = running
            rows += block
res = pd.DataFrame(rows)
res.to_csv("primary_results.csv", index=False)
pd.set_option("display.width", 220)
for setting in ("window", "common"):
    s = res[res.setting == setting]
    t = s.assign(cell=s.A.map("{:+.3f}".format) + s.p_holm.map(lambda p: "*" if p < 0.05 else " "))
    print(f"\n== {setting}: A(alpha), * = Holm p < 0.05")
    print(t.pivot_table(index=["model", "higher", "lower"], columns="alpha", values="cell", aggfunc="first").to_string())
print("\n== window, alpha 1.0: change in each direction, all sentences")
print(res[(res.setting == "window") & (res.alpha == 1.0)][["model", "higher", "lower", "change_higher", "change_lower", "A", "p_holm"]].round(4).to_string(index=False))
