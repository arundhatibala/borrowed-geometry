#!/usr/bin/env python3
"""Pre-specified predictive analysis (METHODOLOGY.md, specified 2026-12-03) -> predictive_results.csv.

Rows: (model, layer setting, direction, alpha) of the scored full run, Llama, Apertus, Qwen.
Outcomes: d_comet_stay (COMET change on stayed outputs) and in_target (share staying in the target language),
for the real ablation and, separately, the random control (mean of three draws).
Full model:      outcome ~ model effect + alpha + alpha*relatedness + alpha*resource_gap + alpha*removed_share
Reference model: outcome ~ model effect + alpha + alpha*removed_share
relatedness = cosine of the two languages' directions over the window blocks; resource_gap = ln(removed/generated)
FineWeb-2 token estimates. Ordinary least squares. Reported: in-sample R2 and held-out RMSE under
leave-one-direction-out and leave-one-language-out (all directions generating that language). Nothing is tuned.
"""
import numpy as np
import pandas as pd

TOKENS = {"es": 45976577926, "ca": 443615906, "gl": 70280030, "de": 52489990569, "nl": 14380541815, "af": 102728704}
MODELS = ["llama", "apertus", "qwen"]
d = pd.read_csv("full_runs_summary.csv")
d = d[d.model.isin(MODELS) & (d.condition != "baseline")].copy()
d["cond"] = np.where(d.condition.str.startswith("random"), "random", "real")
d = d.groupby(["model", "setting", "gen", "axis", "alpha", "cond"], as_index=False)[["d_comet_stay", "in_target", "removed_share"]].mean()
cos = pd.read_csv("direction_cosines.csv")
a_col, b_col = [c for c in ("lang_a", "lang_b")]
look = {(r.model, frozenset((r[a_col], r[b_col]))): r.cos_window for _, r in cos.iterrows()}
d["relatedness"] = [look[(m, frozenset((g, a)))] for m, g, a in zip(d.model, d.gen, d.axis)]
d["resource_gap"] = [np.log(TOKENS[a] / TOKENS[g]) for g, a in zip(d.gen, d.axis)]
d["direction"] = d.gen + "-" + d.axis


def design(x, full):
    cols = [(x.model == m).astype(float).to_numpy() for m in MODELS]            # model effects (intercepts)
    al = x.alpha.to_numpy()
    cols += [al, al * x.removed_share.to_numpy()]
    if full:
        cols += [al * x.relatedness.to_numpy(), al * x.resource_gap.to_numpy()]
    return np.column_stack(cols)


def fit(train, test, full, y):
    beta = np.linalg.lstsq(design(train, full), train[y].to_numpy(), rcond=None)[0]
    return design(test, full) @ beta, beta


out = []
for setting in ("window", "common"):
    for cond in ("real", "random"):
        x = d[(d.setting == setting) & (d.cond == cond)].reset_index(drop=True)
        if setting == "common":                     # Qwen's common setting is its window setting
            x = pd.concat([x, d[(d.setting == "window") & (d.cond == cond) & (d.model == "qwen")]], ignore_index=True)
        for y in ("d_comet_stay", "in_target"):
            for full in (False, True):
                pred, beta = fit(x, x, full, y)
                res = x[y].to_numpy() - pred
                row = dict(setting=setting, condition=cond, outcome=y, model="full" if full else "reference", rows=len(x),
                           r2=1 - np.sum(res ** 2) / np.sum((x[y] - x[y].mean()) ** 2))
                for name, key in (("lodo_rmse", "direction"), ("lolo_rmse", "gen")):
                    err = []
                    for held in sorted(x[key].unique()):
                        p, _ = fit(x[x[key] != held], x[x[key] == held], full, y)
                        err += list(x[x[key] == held][y].to_numpy() - p)
                    row[name] = float(np.sqrt(np.mean(np.square(err))))
                names = ["llama", "apertus", "qwen", "alpha", "alpha_x_removed"] + (["alpha_x_related", "alpha_x_gap"] if full else [])
                row.update({f"b_{n}": float(b) for n, b in zip(names, beta)})
                out.append(row)
res = pd.DataFrame(out)
res.to_csv("predictive_results.csv", index=False)
pd.set_option("display.width", 250)
print(res[["setting", "condition", "outcome", "model", "rows", "r2", "lodo_rmse", "lolo_rmse", "b_alpha_x_related", "b_alpha_x_gap", "b_alpha_x_removed"]].round(4).to_string(index=False))
print("outcome SD (window real):", d[(d.setting == "window") & (d.cond == "real")][["d_comet_stay", "in_target"]].std().round(4).to_dict())
