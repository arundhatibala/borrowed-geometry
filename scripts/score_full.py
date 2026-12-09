#!/usr/bin/env python3
"""Score the full run: language ID (fastText, lid_check.py rules) and COMET-Kiwi.

    python score_full.py lid   SHARD NSHARDS     # run WITHOUT HF_HOME (fastText in the default cache)
    python score_full.py comet SHARD NSHARDS     # run WITH HF_HOME=$SCRATCH/hf_cache

Files: every csv in full_runs/ (baselines, real ablation, random control), sorted, every NSHARDS-th from SHARD.
Output: full_runs_scored/<same path>, the original columns plus
  lid, lid_confidence, in_target, the lid_check.py flags (empty, off_target, ..., flagged)   [lid step]
  comet_kiwi                                                                             [comet step]
The lid step writes the file; the comet step adds its column in place. Both skip finished files and write
through a temporary file, so a stopped job can be rerun. Source files are never changed.
"""
import glob, os, sys
import pandas as pd

step, shard, nshards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
RUNS = os.environ.get("RUNS", "full_runs")                       # another run folder with the same layout
ONLY = os.environ.get("ONLY_MODEL")                              # e.g. gemma3: shard over that model's files only
files = sorted(set(glob.glob(f"{RUNS}/*/none/*.csv") + glob.glob(f"{RUNS}/*/*/*/*.csv")))
files = [p for p in files if not ONLY or p.split("/")[1] == ONLY][shard::nshards]
dest = lambda p: os.path.join(f"{RUNS}_scored", os.path.relpath(p, RUNS))


def save(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


if step == "lid":
    sys.path.insert(0, ".")
    import lid_check as L
    model = L.load_model()
    for p in files:
        if os.path.exists(dest(p)):
            continue
        df = pd.read_csv(p)
        res = L.read_file(p, model)
        if len(res) != len(df) or [r["source"] for r in res] != df["source"].astype(str).tolist():
            sys.exit(f"{p}: language-ID rows do not line up with the file")
        df["lid"] = [r["lid"] for r in res]
        df["lid_confidence"] = [r["confidence"] for r in res]
        df["in_target"] = [1 - r["off_target"] for r in res]
        for f in L.FLAGS + ["flagged"]:
            df[f] = [r[f] for r in res]
        save(df, dest(p))
        print("lid", p, f"in_target {df['in_target'].mean():.3f}", flush=True)
elif step == "comet":
    from comet import load_from_checkpoint
    ckpt = glob.glob(os.path.join(os.environ["SCRATCH"], "hf_cache/hub/models--Unbabel--wmt22-cometkiwi-da/"
                                  "snapshots/*/checkpoints/model.ckpt"))[0]
    model = load_from_checkpoint(ckpt)
    for p in files:
        d = dest(p)
        if not os.path.exists(d):
            sys.exit(f"{d}: run the lid step first")
        df = pd.read_csv(d)
        if "comet_kiwi" in df.columns:
            continue
        data = [{"src": str(s), "mt": (str(m) if str(m).strip() and str(m) != "nan" else ".")}
                for s, m in zip(df["source"], df["generated"])]
        df["comet_kiwi"] = model.predict(data, batch_size=64, gpus=1, progress_bar=False).scores
        save(df, d)
        print("comet", p, f"{df['comet_kiwi'].mean():.3f}", flush=True)
else:
    sys.exit("step must be lid or comet")
print("SHARD_DONE", step, shard)
