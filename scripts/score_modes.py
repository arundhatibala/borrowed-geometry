#!/usr/bin/env python3
"""COMET-Kiwi for the shared-versus-unique pilot (test_modes).

Scores the unique and target mode outputs, joins them with the full-direction
outputs and baselines already scored in test_dose_scored (same 50 sentences,
Llama, window layers), and writes test_modes_summary.csv:
mean COMET change against the baseline, standard error and the mean removed share, per generated language, mode and alpha.
Run from thesis-final on a GPU. Refuses to overwrite.
"""
import glob
import os
import re
import sys

import pandas as pd
from comet import load_from_checkpoint

OUT = "test_modes_summary.csv"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
ckpt = glob.glob(os.path.join(os.environ["SCRATCH"],
                              "hf_cache/hub/models--Unbabel--wmt22-cometkiwi-da/snapshots/*/checkpoints/model.ckpt"))[0]
model = load_from_checkpoint(ckpt)
M = os.environ.get("MODEL", "llama")


def score(df):
    data = [{"src": s, "mt": m if str(m).strip() else "."} for s, m in zip(df["source"], df["generated"].fillna(""))]
    return model.predict(data, batch_size=32, gpus=1, progress_bar=False).scores


rows = []
for mode in ("unique", "target"):
    for path in sorted(glob.glob(f"test_modes/{M}/{mode}/*.csv")):
        gen, axis, alpha = re.match(r"(\w+)_ablate_(\w+)_probe_gap_mode\w+_L[\d_]+_a([\d.]+)_", os.path.basename(path)).groups()
        df = pd.read_csv(path)
        df["comet"] = score(df)
        rows.append((M, gen, axis, mode, float(alpha), df, None))
        print("scored", path, flush=True)

out = []
for m, gen, axis, mode, alpha, df, in_target in rows:
    base = pd.read_csv(glob.glob(f"test_dose_scored/{m}/none/{gen}_ablate_{axis}_none_*.csv")[0]).set_index("source")["comet_kiwi"]
    delta = df.set_index("source")["comet"] - base
    out.append(dict(model=m, gen=gen, axis=axis, mode=mode, alpha=alpha, delta=delta.mean(),
                    se=delta.std(ddof=1) / len(delta) ** 0.5, removed_share=df["removed_share_prompt"].mean()))
# full-direction runs already scored
for path in sorted(glob.glob(f"test_dose_scored/{M}/window/*probe_gap*.csv")):
    gen, axis, alpha = re.match(r"(\w+)_ablate_(\w+)_probe_gap_L[\d_]+_a([\d.]+)_", os.path.basename(path)).groups()
    if float(alpha) not in (0.2, 0.4, 0.5):
        continue
    df = pd.read_csv(path)
    base = pd.read_csv(glob.glob(f"test_dose_scored/{M}/none/{gen}_ablate_{axis}_none_*.csv")[0]).set_index("source")["comet_kiwi"]
    delta = df.set_index("source")["comet_kiwi"] - base
    out.append(dict(model=M, gen=gen, axis=axis, mode="full", alpha=float(alpha), delta=delta.mean(),
                    se=delta.std(ddof=1) / len(delta) ** 0.5, removed_share=float("nan")))
pd.DataFrame(out).to_csv(OUT, index=False)
print(pd.DataFrame(out).sort_values(["gen", "alpha", "mode"]).round(3).to_string())
