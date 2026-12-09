#!/usr/bin/env python3
"""Grammar minimal pairs under ablation of the relative's direction.

    python grammar_pairs.py --model llama --pairs pairs.tsv --baseline_only     # check sentences, no ablation
    python grammar_pairs.py --model llama --pairs pairs.tsv                     # the experiment

For each pair the model gets the SAME translation prompt as the main runs, and we compare the log-probability it
gives the correct and the wrong sentence as the answer:  margin = logp(correct) - logp(wrong).
Ablation matches generation: at the window blocks, every position that would be the last token while generating
(the last prompt token and every answer token) has alpha*(h.v) removed, v = the relative's direction.
Conditions: none; relative at alpha 0.6 and 1.0; random direction (orthogonal to v, same amount) at 0.6 and 1.0.

DESIGN AND PREDICTION (fixed 2026-12-07, before any ablated score):
  measure = change in margin from `none`, per pair, averaged by type (shared / different from the relative).
  Pattern transfer predicts: removing the relative LOWERS the margin on shared patterns clearly more than on
  different patterns (which stay or rise), and more than the random direction does. If shared and different
  patterns fall alike, it is general damage, not transfer of patterns. Test: permutation of type labels over pairs.
Only pairs with speaker_ok = yes enter the experiment, unless --include_unchecked (a pilot, to be labelled so).
"""
import argparse, datetime, hashlib, os, sys
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
from reference_convergence import MODELS

SETUP = {"llama": ("references-llama", [27, 28, 29, 30]), "apertus": ("references-apertus-50", [27, 28, 29, 30]),
         "qwen": ("references-qwen", [31, 32, 33, 34])}
NAMES = {"gl": "Galician", "af": "Afrikaans"}
DATE = datetime.datetime(2024, 7, 26)

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=SETUP)
p.add_argument("--pairs", default="pairs.tsv")
p.add_argument("--baseline_only", action="store_true")
p.add_argument("--include_unchecked", action="store_true")
p.add_argument("--out", default=None)
a = p.parse_args()
out = a.out or f"grammar_{'baseline' if a.baseline_only else 'results'}_{a.model}.csv"
if os.path.exists(out):
    sys.exit(f"{out} exists")
pairs = pd.read_csv(a.pairs, sep="\t")
if not a.baseline_only and not a.include_unchecked:
    pairs = pairs[pairs["speaker_ok"].astype(str).str.strip().str.lower() == "yes"]
    if pairs.empty:
        sys.exit("No pair is marked speaker_ok = yes. Have the sentences checked, or pass --include_unchecked for a pilot.")

vec_dir, blocks = SETUP[a.model]
vecs = np.load(os.path.join(vec_dir, "contrastive_vectors.npz"))
name, rev = MODELS[a.model]
tok = AutoTokenizer.from_pretrained(name, revision=rev)
model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.bfloat16, device_map="auto",
                                             attn_implementation="sdpa").eval()
device = next(model.parameters()).device
STATE = {"on": False, "start": 0, "alpha": 0.0, "random": False, "lang": None}


def unit(x):
    return x / (x.norm() + 1e-8)


def direction(lang, block):
    return unit(torch.tensor(vecs[f"v_{lang}"][block + 1], dtype=torch.float32))


def random_direction(v, lang, block):
    seed = int(hashlib.sha256(f"42|{lang}|{block}".encode()).hexdigest()[:8], 16)
    r = torch.randn(v.shape, generator=torch.Generator().manual_seed(seed))
    return unit(r - torch.dot(r, v) * v)


def make_hook(block):
    cache = {}

    def hook(module, inputs, output):
        if not STATE["on"]:
            return output
        hidden = output if isinstance(output, torch.Tensor) else output[0]
        lang = STATE["lang"]
        if lang not in cache:
            v = direction(lang, block)
            cache[lang] = (v, random_direction(v, lang, block))
        v, r = (x.to(hidden.device) for x in cache[lang])
        part = hidden[:, STATE["start"]:, :].float()
        proj = part @ v
        part = part - STATE["alpha"] * proj.unsqueeze(-1) * (r if STATE["random"] else v)
        hidden[:, STATE["start"]:, :] = part.to(hidden.dtype)
        return output

    return hook


for b in blocks:
    model.model.layers[b].register_forward_hook(make_hook(b))


def prompt_ids(english, lang):
    content = (f"Translate the following sentence from English to {NAMES[lang]}.\n"
               f"Output only the translation, with no explanations or extra text.\n\n{english}")
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False, date_string=DATE.strftime("%d %b %Y"),
                                   strftime_now=DATE.strftime)
    return tok(text, add_special_tokens=False)["input_ids"]


def logp(prompt, answer):
    ans = tok(answer, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([prompt + ans], device=device)
    STATE["start"] = len(prompt) - 1
    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits[0, len(prompt) - 1:-1].float()
    return float(torch.log_softmax(logits, dim=-1)[torch.arange(len(ans)), torch.tensor(ans, device=device)].sum())


conditions = [("none", 0.0)] if a.baseline_only else \
    [("none", 0.0), ("relative", 0.6), ("relative", 1.0), ("random", 0.6), ("random", 1.0)]
rows = []
for _, pr in pairs.iterrows():
    prompt = prompt_ids(pr["english"], pr["lang"])
    for cond, alpha in conditions:
        STATE.update(on=cond != "none", alpha=alpha, random=cond == "random", lang=pr["relative"])
        good, bad = logp(prompt, pr["correct"]), logp(prompt, pr["wrong"])
        rows.append(dict(id=pr["id"], lang=pr["lang"], relative=pr["relative"], type=pr["type"], pattern=pr["pattern"],
                         condition=cond, alpha=alpha, logp_correct=good, logp_wrong=bad, margin=good - bad))
res = pd.DataFrame(rows)
res.to_csv(out, index=False)
base = res[res.condition == "none"]
print("\nBASELINE: share of pairs where the model prefers the correct sentence")
print(base.assign(ok=base.margin > 0).groupby(["lang", "type", "pattern"])["ok"].mean().round(2).to_string())
if not a.baseline_only:
    m = res.merge(base[["id", "margin"]].rename(columns={"margin": "base"}), on="id")
    m = m[m.condition != "none"].assign(change=lambda x: x.margin - x.base)
    print("\nCHANGE IN MARGIN (negative = the model became less sure of the correct form)")
    print(m.pivot_table(index=["lang", "type"], columns=["condition", "alpha"], values="change").round(2).to_string())
    rng = np.random.default_rng(42)
    print("\nshared minus different, relative removed (negative supports pattern transfer); permutation p over pairs")
    for (lang, alpha), g in m[m.condition == "relative"].groupby(["lang", "alpha"]):
        x, lab = g["change"].to_numpy(), (g["type"] == "shared").to_numpy()
        obs = x[lab].mean() - x[~lab].mean()
        null = []
        for _ in range(10000):
            s = rng.permutation(lab)
            null.append(x[s].mean() - x[~s].mean())
        pval = (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / 10001
        print(f"  {lang} alpha {alpha}: {obs:+.2f}  p={pval:.4f}")
print("GRAMMAR_DONE", out)
