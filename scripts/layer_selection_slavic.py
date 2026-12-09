#!/usr/bin/env python3
"""Layer selection for the Slavic family, same rule as layer_selection.py.

Belarusian is the generated (lower-resource) language, ru and uk the axes (fallback ru, like es and nl before).
Hidden states of the saved Belarusian TRANSLATIONS of the 500 layer-selection sentences, averaged over tokens;
mean |h . v| per hidden-state index; keep indices in the second half with mean_abs >= mean + sigma * std
(sigma 0.25, final index excluded); intersection of the two axes, else the ru set. Blocks = index - 1.
Also prints whether the result falls inside the fixed window for that model.
"""
import argparse, json, os, sys
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
from layer_selection import pick
from reference_convergence import MODELS

WINDOW = {"llama": [27, 28, 29, 30], "apertus": [27, 28, 29, 30], "qwen": [31, 32, 33, 34]}
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=MODELS)
args = parser.parse_args()
out = f"layer_selection_v2/{args.model}_slavic.json"
if os.path.exists(out):
    sys.exit(f"{out} exists")
wanted = set(pd.read_csv("splits/layer_selection.csv")["sentence"].astype(str).str.strip())
vecs = np.load(f"references-slavic-{args.model}/contrastive_vectors.npz")
name, revision = MODELS[args.model]
tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map="auto",
                                             attn_implementation="eager", low_cpu_mem_usage=True).eval()
device = next(model.parameters()).device
df = pd.read_csv(f"slavic_tr_scored/{args.model}/layer_selection/be_ablate_be_none_Lnone_a0.0_t0.0.csv")
df["_s"] = df["source"].astype(str).str.strip()
df = df[df["_s"].isin(wanted)].drop_duplicates("_s")
if len(df) != len(wanted):
    sys.exit(f"{len(df)} of {len(wanted)} sentences found")
states = []
for text in df["generated"].fillna("").astype(str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.inference_mode():
        o = model(**inputs, output_hidden_states=True, use_cache=False)
    states.append(np.stack([h[0].float().mean(dim=0).cpu().numpy() for h in o.hidden_states]))
states = np.stack(states)
curves, picks = {}, {}
for axis in ("ru", "uk"):
    v = vecs[f"v_{axis}"]; v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    curves[axis] = [float(x) for x in np.abs((states * v[None]).sum(axis=2)).mean(axis=0)]
    picks[axis] = pick(curves[axis], 0.25, False)
common = sorted(set(picks["ru"]) & set(picks["uk"]))
indices = common or picks["ru"]
blocks = [i - 1 for i in indices]
result = {"model": args.model, "n_sentences": len(wanted), "sigma": 0.25, "include_final": False,
          "pairs": picks, "used_fallback": not common, "hidden_state_indices": indices, "blocks_to_ablate": blocks,
          "fixed_window": WINDOW[args.model], "inside_window": [b for b in blocks if b in WINDOW[args.model]]}
json.dump(result, open(out, "w"), indent=2)
pd.DataFrame([{"axis": a, "layer": i, "mean_abs_proj": x} for a, c in curves.items() for i, x in enumerate(c)]).to_csv(
    f"layer_selection_v2/{args.model}_slavic_projections.csv", index=False)
print("RESULT", json.dumps(result))
