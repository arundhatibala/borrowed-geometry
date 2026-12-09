#!/usr/bin/env python3
"""Gemma 3 12B: score its baseline translations of the reference (815) and layer-selection (500) sets
with COMET-Kiwi and write one file per language in the format the other models use:
translations/gemma3/translations_{name}_gemma-3-12b-it.csv with columns sentence, translation, comet_kiwi, split.
The evaluation set is not touched. Refuses to overwrite.
"""
import glob, os, sys
import pandas as pd
from comet import load_from_checkpoint

NAMES = {"es": "spanish", "ca": "catalan", "gl": "galician", "de": "german", "nl": "dutch", "af": "afrikaans"}
OUT = "translations/gemma3"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
ckpt = glob.glob(os.path.join(os.environ["SCRATCH"],
                              "hf_cache/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/*/checkpoints/model.ckpt"))[0]
model = load_from_checkpoint(ckpt)
frames = {}
for code in NAMES:
    parts = []
    for split, n in (("reference", 815), ("layer_selection", 500)):
        files = glob.glob(f"gemma_tr/gemma/{split}/{code}_ablate_{code}_none_*.csv")
        if len(files) != 1:
            sys.exit(f"{code} {split}: expected one file, found {files}")
        df = pd.read_csv(files[0])
        if len(df) != n:
            sys.exit(f"{code} {split}: {len(df)} rows, expected {n}")
        df = df.rename(columns={"source": "sentence", "generated": "translation"})
        df["split"] = split
        parts.append(df[["sentence", "translation", "split"]])
    df = pd.concat(parts, ignore_index=True)
    data = [{"src": str(s), "mt": (str(m) if str(m).strip() and str(m) != "nan" else ".")}
            for s, m in zip(df["sentence"], df["translation"])]
    df["comet_kiwi"] = model.predict(data, batch_size=32, gpus=1, progress_bar=False).scores
    frames[code] = df
    for split in ("reference", "layer_selection"):
        s = df[df["split"] == split]["comet_kiwi"]
        print(f"scored {code} {split}: mean {s.mean():.3f}, >=0.85 {(s >= 0.85).sum()}/{len(s)}", flush=True)
os.makedirs(OUT)
for code, df in frames.items():
    df.to_csv(os.path.join(OUT, f"translations_{NAMES[code]}_gemma-3-12b-it.csv"), index=False)
print("PREPARE_DONE")
