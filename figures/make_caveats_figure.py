#!/usr/bin/env python3
"""The two results that limit the claim -> professor_caveats.svg. Standard library only.
A: matched_summary.csv (Llama, 500 sentences, alpha 1). B: primary_results.csv and equal_amount_results.csv (2,000 sentences)."""
from html import escape
S, B, R, INK, MUTE, LINE = "#14497a", "#8fbbe0", "#b5b5b5", "#1d1d1f", "#5f6368", "#d9dce1"
U = "#7a1f4b"
W, H = 1200, 900
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
def t(x, y, s, size=16, fill=INK, weight=400, anchor="start"):
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
def r(x, y, w, h, fill):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
def grid(x0, x1, base, scale, top):
    v = 0.0
    while v <= top + 1e-9:
        y = base - v * scale
        o.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{LINE}"/>'); t(x0 - 8, y + 4, f"{v:.1f}", 12, MUTE, anchor="end")
        v += 0.1
def bar(x, base, scale, val, col, label=None, w=44):
    h = max(val * scale, 1.5); r(x, base - h, w, h, col); t(x + w / 2, base - h - 7, label or f"{val:.2f}", 12, INK, anchor="middle")

t(40, 50, "What limits the claim", 26, weight=700)
t(40, 92, "A. Is it really the relative? Not settled.", 19, U, 700)
t(40, 118, "Same amount taken along other languages’ directions does about as much damage (Llama, quality lost at full strength)", 15)
for x, col, lab in ((40, S, "Relative removed"), (230, U, "Same amount, unrelated languages (three, mean with range)"), (680, R, "Same amount, random direction")):
    r(x, 134, 14, 14, col); t(x + 22, 146, lab, 14, MUTE)
base, scale = 390, 420
grid(90, 1150, base, scale, 0.5)
for i, (name, real, mean, lo, hi, rnd) in enumerate((("Galician (Spanish)", .061, .068, .041, .097, .011), ("Afrikaans (Dutch)", .344, .398, .357, .427, .029),
                                                     ("Dutch (Afrikaans), a big language", .010, .200, .099, .293, .009))):
    gx = 170 + i * 340
    bar(gx, base, scale, real, S); bar(gx + 54, base, scale, mean, U, " "); t(gx + 76, base - hi * scale - 8, f"{lo:.2f} to {hi:.2f}", 12, INK, anchor="middle"); bar(gx + 108, base, scale, rnd, R)
    cx = gx + 76
    o.append(f'<line x1="{cx}" y1="{base - hi*scale}" x2="{cx}" y2="{base - lo*scale}" stroke="{INK}" stroke-width="2"/>')
    t(gx + 76, base + 22, name, 15, anchor="middle")

t(40, 470, "B. How much is just “there was more to remove”? A lot in Apertus.", 19, U, 700)
t(40, 496, "Gap between the two directions (smaller language’s loss minus bigger language’s loss)", 15)
for x, col, lab in ((40, S, "Same strength α = 1 (planned test)"), (360, B, "Same amount removed (added afterwards)")):
    r(x, 512, 14, 14, col); t(x + 22, 524, lab, 14, MUTE)
base, scale = 800, 480
grid(90, 1150, base, scale, 0.5)
data = (("Spanish–Galician", (("Llama", .061, .018), ("Apertus", .121, .008), ("Qwen", .280, .319))),
        ("Dutch–Afrikaans", (("Llama", .391, .261), ("Apertus", .278, .005), ("Qwen", .445, .420))))
for j, (pair, rows) in enumerate(data):
    x0 = 120 + j * 530
    t(x0 + 220, base + 48, pair, 16, weight=700, anchor="middle")
    for i, (m, a, b) in enumerate(rows):
        gx = x0 + i * 155
        bar(gx + 20, base, scale, a, S); bar(gx + 70, base, scale, b, B)
        t(gx + 67, base + 22, m, 14, anchor="middle")
t(40, 880, "A is exploratory: the forced push goes past zero, so it is not a true removal. B’s method was chosen after an informal look at the results.", 13, MUTE)
o.append("</svg>")
open("professor_caveats.svg", "w").write("\n".join(o))
