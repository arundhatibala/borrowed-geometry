#!/usr/bin/env python3
"""Dose-response bar charts in the style of the thesis defence slides (24 and 27) -> plots_defense_style/.

From full_runs_summary.csv: window layers, change in COMET-Kiwi on ALL sentences against no ablation,
error bars +-1.96 standard errors. Panel name x/y = generate x, ablate y.
  dose_response_<model>.png   one panel per forward direction, plus random controls (grey)
  asymmetry_grid_<model>.png  rows = strength, columns = a pair's two directions side by side
Shaded panels: the closest-relative pairs (gl/es, af/nl). Refuses to overwrite.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "plots_defense_style"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
os.makedirs(OUT)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv("full_runs_summary.csv")
d = d[(d.setting == "window") & (d.condition != "baseline")].copy()
d["cond"] = d.condition.where(~d.condition.str.startswith("random"), "random")
d = d.groupby(["model", "gen", "axis", "alpha", "cond"], as_index=False)[["d_comet_all", "se_all"]].mean()
MODELS = [("llama", "Llama-3.1-8B"), ("apertus", "Apertus-8B"), ("qwen", "Qwen3-8B")]
ALPHAS = [0.2, 0.4, 0.6, 0.8, 1.0]
COL = {"gl/es": "#4f52a5", "es/gl": "#a9abd8", "gl/ca": "#b95a7c", "ca/gl": "#e49bb2", "ca/es": "#d29b7c",
       "es/ca": "#b5673c", "af/nl": "#326e52", "nl/af": "#76c3a0", "af/de": "#d19e47", "de/af": "#e3c57e",
       "de/nl": "#8fb5e6", "nl/de": "#2f619a"}
SHADE, EDGE, GREY = "#e9f2ea", "#2f6b45", "#86877f"
HIGHLIGHT = {"gl/es", "af/nl"}


def get(model, name, alpha, cond="real"):
    gen, axis = name.split("/")
    r = d[(d.model == model) & (d.gen == gen) & (d.axis == axis) & (d.alpha == alpha) & (d.cond == cond)]
    return None if r.empty else (float(r.d_comet_all.iloc[0]), 1.96 * float(r.se_all.iloc[0]))


def style(ax, shaded):
    ax.axhline(0, color="#9a9a9a", lw=0.8, ls="--", zorder=1)
    ax.grid(axis="y", color="#eeeeee", lw=0.6, zorder=0)
    if shaded:
        ax.set_facecolor(SHADE)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(EDGE); s.set_linewidth(1.2)


def draw(ax, x, value, err, color, span, width):
    ax.bar(x, value, width=width, color=color, zorder=2)
    ax.errorbar(x, value, yerr=err, color="#555555", lw=0.9, capsize=2.5, zorder=3)
    y = min(value - err, 0) - 0.015 * span if value < 0 else max(value + err, 0) + 0.015 * span
    ax.text(x, y, f"{value:+.3f}", ha="center", va="top" if value < 0 else "bottom", fontsize=6.5, color="#333333")


def limits(model, names):
    vals = [get(model, n, a) for n in names for a in ALPHAS]
    low = min(v - e for v, e in (x for x in vals if x))
    high = max(v + e for v, e in (x for x in vals if x))
    top = max(0.04, high) + 0.08 * -low
    return low * 1.15, top


for model, title in MODELS:
    panels = [("gl/es", "real"), ("gl/ca", "real"), ("ca/es", "real"), ("gl/es", "random"),
              ("af/nl", "real"), ("af/de", "real"), ("de/nl", "real"), ("af/nl", "random")]
    lo, hi = limits(model, [n for n, c in panels if c == "real"])
    fig, axes = plt.subplots(1, len(panels), figsize=(19, 4.6), sharey=True)
    for ax, (name, cond) in zip(axes, panels):
        style(ax, name in HIGHLIGHT and cond == "real")
        for i, a in enumerate(ALPHAS):
            r = get(model, name, a, cond)
            if r:
                draw(ax, i, r[0], r[1], GREY if cond == "random" else COL[name], hi - lo, 0.55)
        ax.set_xticks(range(len(ALPHAS)), [f"α={a}" for a in ALPHAS], fontsize=7)
        ax.set_title(name if cond == "real" else f"{name} random", fontsize=10)
        ax.set_ylim(lo, hi)
    axes[0].set_ylabel("Δ COMET-Kiwi vs none")
    fig.suptitle(f"Dose-response — {title}, all sentences", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"dose_response_{model}.png"), dpi=170)
    plt.close(fig)

    pairs = [("gl/es", "es/gl"), ("gl/ca", "ca/gl"), ("ca/es", "es/ca"), ("af/nl", "nl/af"), ("af/de", "de/af"), ("de/nl", "nl/de")]
    lo, hi = limits(model, [n for p in pairs for n in p])
    fig, axes = plt.subplots(len(ALPHAS), len(pairs), figsize=(15, 12), sharey=True)
    for i, a in enumerate(ALPHAS):
        for j, pair in enumerate(pairs):
            ax = axes[i][j]
            style(ax, pair[0] in HIGHLIGHT)
            for k, name in enumerate(pair):
                r = get(model, name, a)
                if r:
                    draw(ax, k, r[0], r[1], COL[name], hi - lo, 0.5)
                else:
                    ax.text(k, lo * 0.5, "not yet\nrun", ha="center", va="center", fontsize=7, color="#777777")
            ax.set_xticks([0, 1], pair, fontsize=7.5)
            ax.set_xlim(-0.6, 1.6)
            ax.set_ylim(lo, hi)
            if i == 0:
                ax.set_title(f"{pair[0]}\nvs\n{pair[1]}", fontsize=9)
        axes[i][0].set_ylabel(f"α={a}\nΔ COMET-Kiwi", fontsize=8)
    fig.suptitle(f"Forward and reverse — {title}, all sentences", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"asymmetry_grid_{model}.png"), dpi=150)
    plt.close(fig)
print(sorted(os.listdir(OUT)))
