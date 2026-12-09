#!/usr/bin/env python3
"""Which output tokens does each language direction push? -> token_readout_<model>.csv and token_readout_<model>_top.csv.

Direct effect of a direction v on the logits: W_unembed @ (final_norm_weight * v), mean over the window blocks
(vector index = block + 1), standardised over the vocabulary. Removing v changes logits by the opposite sign.
Token sets (500 each, count >= 20), by log-odds on the saved baseline outputs of the full run:
  one per target language (against English), and English (against all target outputs).
Also the common component c of the other family. Design and reading rules: METHODOLOGY.md, 2026-12-07.
"""
import collections, glob, os, sys
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
from reference_convergence import MODELS

M = sys.argv[1]
VEC = {"llama": "references-llama", "apertus": "references-apertus-50", "qwen": "references-qwen"}[M]
BLOCKS = {"llama": [27, 28, 29, 30], "apertus": [27, 28, 29, 30], "qwen": [31, 32, 33, 34]}[M]
LANGS = ["es", "ca", "gl", "de", "nl", "af"]
name, rev = MODELS[M]
tok = AutoTokenizer.from_pretrained(name, revision=rev)
model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.bfloat16, device_map="auto").eval()
W = model.get_output_embeddings().weight.detach().float()
nw = model.model.norm.weight.detach().float().to(W.device)


def count(texts):
    c = collections.Counter()
    for ids in tok([str(t) for t in texts], add_special_tokens=False)["input_ids"]:
        c.update(ids)
    return c


counts, english = {}, None
for L in LANGS:
    df = pd.read_csv(sorted(glob.glob(f"full_runs/{M}/none/{L}_ablate_*_none_*.csv"))[0])
    counts[L] = count(df["generated"].dropna())
    if english is None:
        english = count(df["source"])


def top_set(a, b, k=500):
    na, nb = sum(a.values()), sum(b.values())
    score = {t: np.log((c + 0.5) / na) - np.log((b.get(t, 0) + 0.5) / nb) for t, c in a.items() if c >= 20 and t < W.shape[0]}
    return sorted(score, key=score.get, reverse=True)[:k]


sets = {L: top_set(counts[L], english) for L in LANGS}
sets["en"] = top_set(english, sum(counts.values(), collections.Counter()))
vecs = np.load(f"{VEC}/contrastive_vectors.npz")
unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
directions = {L: unit(vecs[f"v_{L}"]) for L in LANGS}
directions["common_for_romance"] = unit(sum(directions[o] for o in ("de", "nl", "af")) / 3)
directions["common_for_germanic"] = unit(sum(directions[o] for o in ("es", "ca", "gl")) / 3)
rows, tops = [], []
for d, arr in directions.items():
    effect = 0
    for b in BLOCKS:
        v = torch.tensor(arr[b + 1], dtype=torch.float32, device=W.device)
        e = W @ (nw * v)
        effect = effect + (e - e.mean()) / e.std()
    effect = (effect / len(BLOCKS)).cpu().numpy()
    for s, ids in sets.items():
        rows.append(dict(model=M, direction=d, token_set=s, mean_z=float(effect[ids].mean()), n=len(ids)))
    order = np.argsort(effect)
    for sign, idx in (("pushes_up", order[::-1][:20]), ("pushes_down", order[:20])):
        tops.append(dict(model=M, direction=d, sign=sign, tokens=" | ".join(tok.decode([int(i)]).strip() for i in idx)))
pd.DataFrame(rows).to_csv(f"token_readout_{M}.csv", index=False)
pd.DataFrame(tops).to_csv(f"token_readout_{M}_top.csv", index=False)
print("TOKEN_READOUT_DONE", M)
