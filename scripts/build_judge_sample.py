#!/usr/bin/env python3
"""Sample of full-run outputs for the LLM judge (lid_judge.py). Sample fixed before any judge result.

Cells: model in the scored full run (Llama, Apertus, Qwen; Gemma when scored) x window setting x
direction in {gl-es, es-gl, af-nl, nl-af} x alpha in {0.6, 1.0}.
  real, off target (fastText)   up to 20 per cell   -> are the leaving outputs really another language?
  real, in target (fastText)    up to 20 per cell   -> does fastText miss language switches?
  random control, any output    up to 20 per cell at alpha 1.0 (three draws pooled)
Seed 42. Writes judge_full/judge_input.jsonl (id, target, source, output: no condition, no fastText label)
and judge_full/judge_key.csv (id, file, row, group, model, gen, axis, alpha, fasttext_in_target). Refuses to overwrite.
"""
import json, os, random, re, sys
import pandas as pd

OUT = "judge_full"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
rng = random.Random(42)
DIRS = [("gl", "es"), ("es", "gl"), ("af", "nl"), ("nl", "af")]
MODELS = [m for m in ("llama", "apertus", "qwen", "gemma3") if os.path.isdir(f"full_runs_scored/{m}")]
cases = []


def take(df, k):
    idx = list(df.index)
    rng.shuffle(idx)
    return df.loc[idx[:k]]


def load(model, setting, cond, gen, axis, alpha):
    import glob
    out = []
    for p in sorted(glob.glob(f"full_runs_scored/{model}/{setting}/{cond}/{gen}_ablate_{axis}_*_a{alpha}_t0.0.csv")):
        df = pd.read_csv(p, usecols=["source", "generated", "in_target", "empty"])
        df["file"], df["row"] = p, range(len(df))
        out.append(df)
    return pd.concat(out, ignore_index=True)


for model in MODELS:
    for gen, axis in DIRS:
        for alpha in ("0.6", "1.0"):
            real = load(model, "window", "real", gen, axis, alpha)
            for group, sub in (("real_off", real[real.in_target == 0]), ("real_in", real[real.in_target == 1])):
                for _, r in take(sub, 20).iterrows():
                    cases.append((group, model, gen, axis, alpha, r))
        parts = [load(model, "window", f"random{d}", gen, axis, "1.0") for d in (0, 1, 2)]
        for _, r in take(pd.concat(parts, ignore_index=True), 20).iterrows():
            cases.append(("random", model, gen, axis, "1.0", r))
rng.shuffle(cases)
os.makedirs(OUT)
with open(os.path.join(OUT, "judge_input.jsonl"), "w", encoding="utf-8") as j, \
     open(os.path.join(OUT, "judge_key.csv"), "w", encoding="utf-8") as k:
    k.write("id,file,row,group,model,gen,axis,alpha,fasttext_in_target\n")
    for n, (group, model, gen, axis, alpha, r) in enumerate(cases):
        ident = f"j{n:06d}"
        j.write(json.dumps({"id": ident, "target": gen, "source": str(r["source"]),
                            "output": "" if pd.isna(r["generated"]) else str(r["generated"])}, ensure_ascii=False) + "\n")
        k.write(f"{ident},{r['file']},{r['row']},{group},{model},{gen},{axis},{alpha},{int(r['in_target'])}\n")
print(len(cases), "cases ->", OUT)
