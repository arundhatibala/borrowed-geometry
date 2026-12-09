#!/usr/bin/env python3
"""Equal-amount comparison -> equal_amount_results.csv.

Is the lower-resource language still hurt more when both directions of a pair remove the same amount?
(Method written 2026-12-07 after an informal look at the run table, so not a blind test.)

Amount of one run = alpha x mean removed_share_prompt (the dose of the predictive analysis); the baseline is 0.
For each model, layer setting and pair, D* is the largest amount BOTH directions reach (the smaller of their two
maxima). For every sentence and each direction, the COMET-Kiwi change (all sentences, against baseline) at D*
and at D*/2 is linearly interpolated between the two runs that bracket it. A = change(higher) - change(lower),
positive when the lower-resource language is hurt more at the same amount. Two-sided sign-flip permutation
(10,000, seed 42), Holm across the four pairs within model, setting and amount level.
Robustness: the same with the absolute amount alpha x removed_abs_prompt. No extrapolation.
"""
import glob
import numpy as np
import pandas as pd

PAIRS = [("es", "gl"), ("nl", "af"), ("ca", "gl"), ("de", "af")]   # (higher, lower)
ALPHAS = ["0.2", "0.4", "0.6", "0.8", "1.0"]
SIGNS = np.random.default_rng(42).choice(np.array([-1.0, 1.0], dtype=np.float32), size=(10000, 2000))


def read(pattern, cols):
    files = glob.glob(pattern)
    if len(files) != 1:
        raise SystemExit(f"{pattern}: {len(files)} files")
    return pd.read_csv(files[0], usecols=["source"] + cols).set_index("source")


def curve(model, setting, gen, axis, column):
    """amounts (6,) and per-sentence changes (6, n), sorted by amount, baseline first."""
    base = read(f"full_runs_scored/{model}/none/{gen}_ablate_{axis}_none_*.csv", ["comet_kiwi"])["comet_kiwi"]
    base = base.sort_index()
    amounts, changes = [0.0], [np.zeros(len(base))]
    for al in ALPHAS:
        x = read(f"full_runs_scored/{model}/{setting}/real/{gen}_ablate_{axis}_probe_gap_L*_a{al}_t0.0.csv",
                 ["comet_kiwi", column]).loc[base.index]
        amounts.append(float(al) * float(x[column].mean()))
        changes.append((x["comet_kiwi"] - base).to_numpy())
    order = np.argsort(amounts)
    return np.array(amounts)[order], np.stack(changes)[order], base.index


def at(amounts, changes, d):
    i = int(np.clip(np.searchsorted(amounts, d), 1, len(amounts) - 1))
    w = (d - amounts[i - 1]) / (amounts[i] - amounts[i - 1])
    return (1 - w) * changes[i - 1] + w * changes[i]


rows = []
for measure, column in (("share", "removed_share_prompt"), ("absolute", "removed_abs_prompt")):
    for model in ("llama", "apertus", "qwen", "gemma3"):
        for setting in ["window"] + ([] if model == "qwen" else ["common"]):
            for level in (1.0, 0.5):
                block = []
                for high, low in PAIRS:
                    ah, ch, ih = curve(model, setting, high, low, column)
                    al_, cl, il = curve(model, setting, low, high, column)
                    if not ih.equals(il):
                        raise SystemExit("sentence sets differ")
                    d_star = level * min(ah.max(), al_.max())
                    vh, vl = at(ah, ch, d_star), at(al_, cl, d_star)
                    diff = (vh - vl).astype(np.float32)
                    null = SIGNS @ diff / len(diff)
                    p = (1 + int(np.sum(np.abs(null) >= abs(diff.mean()) - 1e-12))) / (1 + len(null))
                    block.append(dict(measure=measure, model=model, setting=setting, level=level, higher=high, lower=low,
                                      amount=d_star, change_higher=float(vh.mean()), change_lower=float(vl.mean()),
                                      A=float(diff.mean()), p=p))
                running = 0.0
                for rank, row in enumerate(sorted(block, key=lambda r: r["p"])):
                    running = max(running, min(1.0, (len(block) - rank) * row["p"]))
                    row["p_holm"] = running
                rows += block
res = pd.DataFrame(rows)
res.to_csv("equal_amount_results.csv", index=False)
pd.set_option("display.width", 220)
for measure in ("share", "absolute"):
    s = res[(res.measure == measure) & (res.setting == "window")]
    print(f"\n== window, amount measure: {measure}")
    print(s[["model", "higher", "lower", "level", "amount", "change_higher", "change_lower", "A", "p_holm"]]
          .sort_values(["model", "higher", "level"]).round(4).to_string(index=False))
s = res[(res.measure == "share") & (res.setting == "common") & (res.level == 1.0)]
print("\n== common, share, at D*")
print(s[["model", "higher", "lower", "amount", "change_higher", "change_lower", "A", "p_holm"]].round(4).to_string(index=False))
