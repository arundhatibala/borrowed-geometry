#!/usr/bin/env python3
"""COMET-Kiwi on the Slavic baselines, with two negative controls to test that the metric separates good from bad
in these languages: words shuffled within each output, and outputs paired with the wrong sentence.
Reports mean score for real, shuffled and mismatched, and the share of sentences where real beats mismatched."""
import glob, os, random, sys
import numpy as np, pandas as pd
from comet import load_from_checkpoint
OUT = os.environ.get("CHECK_OUT", "slavic_comet.csv")
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
ckpt = glob.glob(os.path.join(os.environ["SCRATCH"], "hf_cache/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/*/checkpoints/model.ckpt"))[0]
model = load_from_checkpoint(ckpt)
rng = random.Random(42)
def score(src, mt):
    return np.array(model.predict([{"src": s, "mt": (m if str(m).strip() else ".")} for s, m in zip(src, mt)],
                                  batch_size=32, gpus=1, progress_bar=False).scores)
rows = []
for path in sorted(glob.glob(os.environ.get("CHECK_DIR", "slavic_baseline") + "/*/*.csv")):
    m, lang = path.split("/")[1], os.path.basename(path).split("_")[0]
    df = pd.read_csv(path)
    src, mt = df["source"].astype(str).tolist(), df["generated"].fillna("").astype(str).tolist()
    shuf = []
    for t in mt:
        w = t.split(); rng.shuffle(w); shuf.append(" ".join(w))
    mis = mt[1:] + mt[:1]
    real, s2, s3 = score(src, mt), score(src, shuf), score(src, mis)
    rows.append(dict(model=m, lang=lang, n=len(df), real=real.mean(), shuffled=s2.mean(), mismatched=s3.mean(),
                     real_beats_mismatch=(real > s3).mean(), share_above_085=(real >= 0.85).mean()))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).round(3).to_string())
