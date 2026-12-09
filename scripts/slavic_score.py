#!/usr/bin/env python3
"""COMET-Kiwi for every Slavic baseline translation in slavic_tr/; writes slavic_tr_scored/ with a comet_kiwi column."""
import glob, os, sys
import pandas as pd
from comet import load_from_checkpoint
OUT = "slavic_tr_scored"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
ckpt = glob.glob(os.path.join(os.environ["SCRATCH"], "hf_cache/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/*/checkpoints/model.ckpt"))[0]
model = load_from_checkpoint(ckpt)
for path in sorted(glob.glob("slavic_tr/*/*/*.csv")):
    df = pd.read_csv(path)
    data = [{"src": str(s), "mt": (str(m) if str(m).strip() and str(m) != "nan" else ".")} for s, m in zip(df["source"], df["generated"])]
    df["comet_kiwi"] = model.predict(data, batch_size=32, gpus=1, progress_bar=False).scores
    dest = os.path.join(OUT, *path.split("/")[1:3]); os.makedirs(dest, exist_ok=True)
    df.to_csv(os.path.join(dest, os.path.basename(path)), index=False)
    print("scored", path, round(df["comet_kiwi"].mean(), 3), round((df["comet_kiwi"] >= 0.85).mean(), 3), flush=True)
