#!/usr/bin/env python3
"""Primary analysis (METHODOLOGY.md section 7) on the completed Romance/Germanic pairs and the Slavic pairs
-> new_pairs_results.csv.

Change in COMET-Kiwi from no ablation, ALL sentences, window layers. A = change(higher) - change(lower),
positive when the lower-resource language is hurt more. Two-sided sign-flip permutation (10,000, seed 42);
Holm across the pairs of one group (six Romance/Germanic pairs; three Slavic pairs) within model and alpha.
Also the random control (mean of three draws) and the share in the target language for each direction.
"""
import glob
import numpy as np
import pandas as pd

GROUPS = {"full_runs_scored": [("es", "gl"), ("nl", "af"), ("ca", "gl"), ("de", "af"), ("es", "ca"), ("de", "nl")],
          "slavic_runs_scored": [("ru", "be"), ("uk", "be"), ("ru", "uk")]}          # (higher, lower)
SIGNS = np.random.default_rng(42).choice(np.array([-1.0, 1.0], dtype=np.float32), size=(10000, 2000))


def read(pattern):
    files = glob.glob(pattern)
    if len(files) != 1:
        raise SystemExit(f"{pattern}: {len(files)} files")
    df = pd.read_csv(files[0], usecols=["source", "comet_kiwi", "in_target"])
    if len(df) != 2000 or df["comet_kiwi"].isna().any():
        raise SystemExit(f"{files[0]}: incomplete")
    return df.set_index("source").sort_index()


rows = []
for root, pairs in GROUPS.items():
    for model in ("llama", "apertus", "qwen"):
        for alpha in ("0.2", "0.4", "0.6", "0.8", "1.0"):
            block = []
            for high, low in pairs:
                row = dict(group="slavic" if root.startswith("slavic") else "romance_germanic", model=model,
                           alpha=float(alpha), higher=high, lower=low)
                change = {}
                for tag, gen, axis in (("higher", high, low), ("lower", low, high)):
                    b = read(f"{root}/{model}/none/{gen}_ablate_{axis}_none_*.csv")
                    x = read(f"{root}/{model}/window/real/{gen}_ablate_{axis}_probe_gap_L*_a{alpha}_t0.0.csv")
                    change[tag] = (x["comet_kiwi"] - b["comet_kiwi"]).to_numpy()
                    rnd = [read(f"{root}/{model}/window/random{d}/{gen}_ablate_{axis}_random_matched{d}_L*_a{alpha}_t0.0.csv")
                           for d in range(3)]
                    row[f"change_{tag}"] = float(change[tag].mean())
                    row[f"random_{tag}"] = float(np.mean([(r["comet_kiwi"] - b["comet_kiwi"]).mean() for r in rnd]))
                    row[f"in_target_{tag}"] = float(x["in_target"].mean())
                    row[f"base_in_target_{tag}"] = float(b["in_target"].mean())
                    row[f"base_comet_{tag}"] = float(b["comet_kiwi"].mean())
                diff = (change["higher"] - change["lower"]).astype(np.float32)
                null = SIGNS @ diff / len(diff)
                row["A"] = float(diff.mean())
                row["p"] = (1 + int(np.sum(np.abs(null) >= abs(diff.mean()) - 1e-12))) / (1 + len(null))
                block.append(row)
            running = 0.0
            for rank, row in enumerate(sorted(block, key=lambda r: r["p"])):
                running = max(running, min(1.0, (len(block) - rank) * row["p"]))
                row["p_holm"] = running
            rows += block
res = pd.DataFrame(rows)
res.to_csv("new_pairs_results.csv", index=False)
pd.set_option("display.width", 240)
cols = ["model", "higher", "lower", "change_higher", "change_lower", "random_lower", "A", "p_holm", "in_target_higher", "in_target_lower"]
for g in ("slavic", "romance_germanic"):
    s = res[(res.group == g) & (res.alpha == 1.0)]
    print(f"\n== {g}, alpha 1.0")
    print(s[cols].round(3).to_string(index=False))
    t = res[res.group == g].assign(cell=lambda x: x.A.map("{:+.3f}".format) + x.p_holm.map(lambda p: "*" if p < 0.05 else " "))
    print(f"-- {g}: A by alpha (* = Holm p < 0.05)")
    print(t.pivot_table(index=["model", "higher", "lower"], columns="alpha", values="cell", aggfunc="first").to_string())
b = res[(res.group == "slavic") & (res.alpha == 1.0)]
print("\nSlavic baselines (COMET, in target):")
print(b[["model", "higher", "lower", "base_comet_higher", "base_comet_lower", "base_in_target_lower"]].round(3).to_string(index=False))
