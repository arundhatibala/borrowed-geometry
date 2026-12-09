#!/usr/bin/env python3
"""Dose curves of the full run from full_runs_summary.csv -> plots_full/*.png (COMET change on ALL sentences,
the pre-specified primary measure).

Fig 1  fig_dose_comet_<setting>.png : COMET-Kiwi change on stayed outputs vs alpha, main four directions,
       real (solid, band = standard error over sentences) against random control (dashed, mean of 3 draws).
Fig 2  fig_dose_intarget_<setting>.png : share of outputs in the target language, same layout.
Fig 3  fig_middle_<setting>.png : the middle-language directions, real only, with the main low-resource
       direction for reference.
Colour = direction (fixed order); line style = real or random. Refuses to overwrite.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "plots_full"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
os.makedirs(OUT)
d = pd.read_csv("full_runs_summary.csv")
d["cond"] = d["condition"].where(~d["condition"].str.startswith("random"), "random")
MODELS = [("llama", "Llama-3.1-8B"), ("apertus", "Apertus-8B"), ("qwen", "Qwen3-8B"), ("gemma3", "Gemma 3 12B (very little removed)")]
MODELS = [m for m in MODELS if m[0] in set(d["model"])]
NAME = {"gl": "Galician", "es": "Spanish", "ca": "Catalan", "af": "Afrikaans", "nl": "Dutch", "de": "German"}
FAMILIES = [("Romance", [("gl", "es"), ("es", "gl")]), ("Germanic", [("af", "nl"), ("nl", "af")])]
# colour per role: removing the high-resource relative from the low-resource language (hurt) vs the reverse
COL = {("gl", "es"): "#c4432b", ("es", "gl"): "#2b6cb0", ("af", "nl"): "#c4432b", ("nl", "af"): "#2b6cb0"}
INK, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def curve(model, setting, gen, axis, cond, col):
    s = d[(d.model == model) & (d.setting == setting) & (d.gen == gen) & (d.axis == axis) & (d.cond == cond)]
    g = s.groupby("alpha")[[col, "se_all"]].mean().sort_index()
    return g


def baseline_intarget(model, gen, axis):
    return float(d[(d.model == model) & (d.condition == "baseline") & (d.gen == gen) & (d.axis == axis)]["in_target"].iloc[0])


def main_fig(setting, col, ylabel, fname, title):
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(9, 2.6 * len(MODELS) + 0.8), sharex=True, squeeze=False)
    for i, (m, mname) in enumerate(MODELS):
        for j, (fam, pairs) in enumerate(FAMILIES):
            ax = axes[i][j]
            for gen, axis in pairs:
                c = COL[(gen, axis)]
                for cond, ls, lw in (("real", "-", 1.8), ("random", "--", 1.3)):
                    g = curve(m, setting, gen, axis, cond, col)
                    if g.empty:
                        continue
                    x = [0.0] + list(g.index)
                    y0 = 0.0 if col == "d_comet_all" else baseline_intarget(m, gen, axis)
                    y = [y0] + list(g[col])
                    ax.plot(x, y, ls, color=c, lw=lw, marker="o", ms=3.5, mfc=c if cond == "real" else "white",
                            label=f"{NAME[gen]} ← remove {NAME[axis]} ({cond})")
                    if cond == "real" and col == "d_comet_all":
                        se = [0.0] + list(g["se_all"])
                        ax.fill_between(x, [a - 1.96 * b for a, b in zip(y, se)], [a + 1.96 * b for a, b in zip(y, se)],
                                        color=c, alpha=0.15, lw=0)
            if m == "gemma3" and col == "d_comet_all":     # same scale as the first row, not zoomed in
                ax.set_ylim(axes[0][j].get_ylim())
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_title(f"{mname} · {fam}", loc="left", fontsize=9.5, color=INK)
            if col == "in_target":
                ax.set_ylim(0, 1.03)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(MODELS) - 1:
                ax.set_xlabel("ablation strength α")
            if i == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT, fname), dpi=170)
    plt.close(fig)


def middle_fig(setting, fname):
    dirs = [("gl", "es"), ("gl", "ca"), ("ca", "es"), ("ca", "gl"), ("af", "nl"), ("af", "de"), ("de", "nl"), ("de", "af")]
    pal = {("gl", "es"): "#c4432b", ("gl", "ca"): "#e08a1e", ("ca", "es"): "#7b3fa0", ("ca", "gl"): "#2b6cb0",
           ("af", "nl"): "#c4432b", ("af", "de"): "#e08a1e", ("de", "nl"): "#2b6cb0", ("de", "af"): "#4a9d6b"}
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(9, 2.6 * len(MODELS) + 0.8), sharex=True, squeeze=False)
    for i, (m, mname) in enumerate(MODELS):
        for j, sel in enumerate((dirs[:4], dirs[4:])):
            ax = axes[i][j]
            for gen, axis in sel:
                g = curve(m, setting, gen, axis, "real", "d_comet_all")
                if g.empty:
                    continue
                ax.plot([0.0] + list(g.index), [0.0] + list(g["d_comet_all"]), "-", color=pal[(gen, axis)], lw=1.8,
                        marker="o", ms=3.5, label=f"{NAME[gen]} ← remove {NAME[axis]}")
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_title(f"{mname} · {'Romance' if j == 0 else 'Germanic'}", loc="left", fontsize=9.5, color=INK)
            if m == "gemma3":
                ax.set_ylim(axes[0][j].get_ylim())
            if j == 0:
                ax.set_ylabel("COMET-Kiwi change (all sentences)")
            if i == len(MODELS) - 1:
                ax.set_xlabel("ablation strength α")
            if i == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle(f"All directions, real ablation ({setting} layers)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT, fname), dpi=170)
    plt.close(fig)


for setting in ("window", "common"):
    if d[(d.setting == setting)].empty:
        continue
    note = "window layers" if setting == "window" else "common layers"
    main_fig(setting, "d_comet_all", "COMET-Kiwi change (all sentences)", f"fig_dose_comet_{setting}.png",
             f"Quality change vs ablation strength, real (solid, ±1.96 SE) and random control (dashed) — {note}")
    main_fig(setting, "in_target", "share in the target language", f"fig_dose_intarget_{setting}.png",
             f"Outputs staying in the target language — {note}")
    middle_fig(setting, f"fig_middle_{setting}.png")
print(sorted(os.listdir(OUT)))
