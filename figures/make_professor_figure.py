#!/usr/bin/env python3
"""One-page summary figure for supervisors -> professor_summary.svg. Standard library only.
Numbers read from ../lid_check_saved/new_pairs_results.csv: change in COMET-Kiwi at alpha = 1, all 2,000
sentences, window layers. Run from figures/."""
import csv
from html import escape

S, B, R, INK, MUTE, LINE = "#14497a", "#8fbbe0", "#b5b5b5", "#1d1d1f", "#5f6368", "#d9dce1"
W, H = 1200, 1530
res = {(r["higher"], r["lower"], r["model"]): r
       for r in csv.DictReader(open("../lid_check_saved/new_pairs_results.csv")) if float(r["alpha"]) == 1.0}
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
     f'<rect width="{W}" height="{H}" fill="#ffffff"/>']


def t(x, y, s, size=16, fill=INK, weight=400, anchor="start"):
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')


def r(x, y, w, h, fill, stroke="none", rx=0):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" rx="{rx}"/>')


t(40, 52, "Removing a bigger relative’s direction often hurts the smaller language more than the reverse", 24, weight=700)
t(40, 82, "English-to-X translation · Llama-3.1-8B, Apertus-8B, Qwen3-8B · 2,000 held-out sentences · 9 pairs in 3 families", 16, MUTE)

t(40, 128, "1. Question", 19, S, 700)
t(40, 154, "Does a smaller language depend on its bigger relatives inside the model?", 16)

t(40, 198, "2. Method", 19, S, 700)
boxes = [("Build a direction", "v = language − English", "(unit length)"),
         ("Remove it while translating", "h′ = h − α (h · v) v", "at 4 late layers"),
         ("Score the translation", "Δ = quality removed − normal", "quality = COMET-Kiwi")]
for i, (a, b, c) in enumerate(boxes):
    x = 40 + i * 385
    r(x, 212, 350, 92, "#f3f6fa", LINE, 8)
    t(x + 175, 238, a, 16, weight=700, anchor="middle")
    t(x + 175, 266, b, 18, S, anchor="middle")
    t(x + 175, 290, c, 14, MUTE, anchor="middle")
    if i < 2:
        t(x + 367, 265, "→", 22, MUTE, anchor="middle")

t(40, 348, "3. Result: quality lost at full strength (longer bar = more damage)", 19, S, 700)
for x, col, lab in ((40, S, "Smaller language, bigger one removed"), (350, B, "Bigger language, smaller one removed"),
                    (665, R, "Smaller language, random direction removed")):
    r(x, 364, 14, 14, col)
    t(x + 22, 376, lab, 14, MUTE)

rows = [("Romance", [("es", "gl", "Spanish → Galician"), ("es", "ca", "Spanish → Catalan"), ("ca", "gl", "Catalan → Galician")]),
        ("Germanic", [("nl", "af", "Dutch → Afrikaans"), ("de", "af", "German → Afrikaans"), ("de", "nl", "German → Dutch")]),
        ("Slavic", [("ru", "be", "Russian → Belarusian"), ("uk", "be", "Ukrainian → Belarusian"), ("ru", "uk", "Russian → Ukrainian")])]
scale = 340
for j, (family, pairs) in enumerate(rows):
    base = 620 + j * 240
    t(40, base - 200, family, 16, S, 700)
    for i, (high, low, title) in enumerate(pairs):
        x0 = 75 + i * 375
        t(x0 + 170, base - 182, title, 15, weight=700, anchor="middle")
        for v in (0, .1, .2, .3, .4, .5):
            y = base - v * scale
            o.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + 340}" y2="{y}" stroke="{LINE}" stroke-width="1"/>')
            if i == 0:
                t(x0 - 8, y + 4, f"{v:.1f}", 12, MUTE, anchor="end")
        for k, model in enumerate(("llama", "apertus", "qwen")):
            d = res[(high, low, model)]
            gx = x0 + 10 + k * 112
            for n, (key, col) in enumerate((("change_lower", S), ("change_higher", B), ("random_lower", R))):
                val = max(-float(d[key]), 0.0)
                h = max(val * scale, 1.5)
                r(gx + n * 33, base - h, 29, h, col)
                t(gx + n * 33 + 14.5, base - h - 5, f"{val:.2f}".lstrip("0"), 11.5, INK, anchor="middle")
            t(gx + 48, base + 18, model.capitalize(), 13, anchor="middle")

t(40, 1180, "4. What holds and what does not", 19, S, 700)
checks = [("Holds", "Smaller language hurt significantly more in 22 of 27 cases; by 0.1 or more in 11"),
          ("Holds", "A random direction taking the same amount does much less harm where the effect is large"),
          ("Limit", "Size varies a lot: tiny for German pairs, none or reversed for Catalan → Galician"),
          ("Failed", "“The closest relative matters most”: not borne out in Slavic"),
          ("Caution", "Many damaged outputs leave the language (English, or Latin script for Belarusian)"),
          ("Open", "Unrelated directions forced to the same amount also cause damage (Romance, Germanic)")]
for i, (tag, text) in enumerate(checks):
    y = 1198 + i * 34
    col, bg = ((S, "#e6eef7") if tag == "Holds" else ("#7a1f4b", "#f6e6ee"))
    r(40, y, 130, 26, bg, "none", 5)
    t(105, y + 18, tag, 13, col, 700, "middle")
    t(186, y + 18, text, 16)

r(40, 1430, 1120, 48, "#f3f6fa", LINE, 8)
t(58, 1460, "Why it happens is still open   ·   No human check of the outputs", 15)
t(40, 1508, "Arrow: direction removed → language translated into (dark bars). Light bars are the reverse.", 13, MUTE)
o.append("</svg>")
open("professor_summary.svg", "w").write("\n".join(o))
print("written")
