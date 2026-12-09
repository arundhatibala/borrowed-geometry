#!/usr/bin/env python3
"""COMET-Kiwi (wmt22-cometkiwi-da) for the small ablated test.

Scores every test_ablate/<model>/<setting>/*.csv (source = English sentence,
mt = generated text) and writes the score next to each row to
test_control_scored/. Also writes test_control_summary.csv: mean score per file and
the mean change against the unablated output for the same sentences.
Refuses to overwrite. Run from thesis-final on a GPU node.
"""
import glob
import os
import re
import sys

import pandas as pd
from comet import load_from_checkpoint

OUT, SUMMARY = "test_control_scored", "test_control_summary.csv"
if os.path.exists(OUT) or os.path.exists(SUMMARY):
    sys.exit(f"{OUT} or {SUMMARY} exists")
os.makedirs(OUT)
ckpt = glob.glob(os.path.join(os.environ["SCRATCH"], "hf_cache/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/*/checkpoints/model.ckpt"))[0]
model = load_from_checkpoint(ckpt)

files = sorted(glob.glob("test_control/*/*/*.csv"))
frames = {}
for path in files:
    df = pd.read_csv(path)
    df["generated"] = df["generated"].fillna("").astype(str)
    data = [{"src": s, "mt": m if m.strip() else "."} for s, m in zip(df["source"], df["generated"])]
    scores = model.predict(data, batch_size=32, gpus=1, progress_bar=False).scores
    df["comet_kiwi"] = scores
    mdl, setting = path.split("/")[1:3]
    dest = os.path.join(OUT, mdl, setting)
    os.makedirs(dest, exist_ok=True)
    df.to_csv(os.path.join(dest, os.path.basename(path)), index=False)
    frames[path] = df
    print("scored", path, round(df["comet_kiwi"].mean(), 4), flush=True)

rows = []
for path, df in frames.items():
    mdl, setting, name = path.split("/")[1:]
    if setting == "none":
        continue
    gen, axis, blocks, alpha = re.match(
        r"(\w+)_ablate_(\w+)_random_matched0_L([\d_]+)_a([\d.]+)_", name).groups()
    base = frames[glob.glob(f"test_control/{mdl}/none/{gen}_ablate_{axis}_none_*.csv")[0]]
    base = base.set_index("source")["comet_kiwi"]
    delta = df.set_index("source")["comet_kiwi"] - base
    rows.append({"model": mdl, "setting": setting, "gen": gen, "axis": axis,
                 "alpha": float(alpha), "blocks": blocks.replace("_", ","),
                 "n": len(df), "comet_ablated": df["comet_kiwi"].mean(),
                 "comet_baseline": base.mean(), "delta": delta.mean(),
                 "delta_se": delta.std(ddof=1) / len(delta) ** 0.5})
pd.DataFrame(rows).to_csv(SUMMARY, index=False)
print(pd.DataFrame(rows).round(4).to_string())
