#!/usr/bin/env python3
"""Slavic reference directions, same recipe as extract-ref-apertus.py.

Per language: keep reference-set translations with COMET-Kiwi >= 0.85, sample 50 (pandas random_state=42),
hidden states of a neutral continuation prompt in that language, averaged over tokens then sentences,
l2-normalised. English reference: the English sentences of the FIRST language's (ru) sample with the English
prompt. Direction = unit(language reference - English reference). Saves contrastive_vectors.npz (v_ru, v_uk, v_be)
and the sampled sentences. Refuses to overwrite.
Prompt wording (to be checked by a speaker of each language):
  ru: Продолжи следующее предложение: {sentence}
  uk: Продовжи наступне речення: {sentence}
  be: Працягні наступны сказ: {sentence}
"""
import argparse, json, os, sys
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
from reference_convergence import MODELS

PROMPTS = {"ru": "Продолжи следующее предложение: {sentence}", "uk": "Продовжи наступне речення: {sentence}",
           "be": "Працягні наступны сказ: {sentence}", "en": "Continue the following sentence: {sentence}"}
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=MODELS)
parser.add_argument("--min_comet", type=float, default=0.85)
parser.add_argument("--n", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
out_dir = f"references-slavic-{args.model}"
if os.path.exists(os.path.join(out_dir, "contrastive_vectors.npz")):
    sys.exit("output exists")
os.makedirs(out_dir, exist_ok=True)
name, revision = MODELS[args.model]
tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map="auto",
                                             attn_implementation="eager", low_cpu_mem_usage=True).eval()
device = next(model.parameters()).device


def sample(code):
    df = pd.read_csv(f"slavic_tr_scored/{args.model}/reference/{code}_ablate_{code}_none_Lnone_a0.0_t0.0.csv")
    df = df.rename(columns={"source": "sentence", "generated": "translation"})
    good = df[df["comet_kiwi"] >= args.min_comet].reset_index(drop=True)
    print(f"{code}: {len(good)}/{len(df)} pass COMET-Kiwi >= {args.min_comet}")
    if len(good) < args.n:
        sys.exit(f"{code}: only {len(good)} sentences pass, {args.n} needed")
    s = good.sample(n=args.n, random_state=args.seed)
    s[["sentence", "translation", "comet_kiwi"]].to_csv(os.path.join(out_dir, f"sampled_{code}.csv"), index=False)
    return s["sentence"].tolist(), s["translation"].tolist()


def reference(texts, template):
    states = []
    for t in texts:
        inputs = tokenizer(template.format(sentence=t), return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.inference_mode():
            out = model(**inputs, output_hidden_states=True, use_cache=False)
        states.append(np.stack([h[0].float().mean(dim=0).cpu().numpy() for h in out.hidden_states]))
    ref = np.stack(states).mean(axis=0).astype(np.float32)
    return ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8)


samples = {c: sample(c) for c in ("ru", "uk", "be")}
en_ref = reference(samples["ru"][0], PROMPTS["en"])
vecs, pairs = {}, {}
for code in ("ru", "uk", "be"):
    target = reference(samples[code][1], PROMPTS[code])
    v = target - en_ref
    vecs[f"v_{code}"] = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    pairs[code] = {"cosine_sim_by_layer": [float(np.dot(en_ref[i], target[i])) for i in range(len(en_ref))],
                   "n_sentences": args.n, "min_comet": args.min_comet, "seed": args.seed}
    print("done", code, flush=True)
json.dump(pairs, open(os.path.join(out_dir, "reference_pairs.json"), "w"))
np.savez(os.path.join(out_dir, "contrastive_vectors.npz"), en_ref=en_ref, **vecs)
print("saved", out_dir)
