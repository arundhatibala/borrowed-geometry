#!/usr/bin/env python3
"""Gemma 3 12B reference directions, same rule as the other models (extract-ref-apertus.py):

50 translations per language sampled at random (pandas random_state=42) from the reference-set
translations with COMET-Kiwi >= 0.85; English from the source sentences of the Spanish sample;
neutral continuation prompt per language, no chat template; hidden states averaged over tokens, then
sentences, l2-normalised; direction = unit(language reference - English reference).
Saves references-gemma3/contrastive_vectors.npz (v_es ... v_af, en_ref, cosine_sim_*), reference_pairs.json
and the sampled sentences. Refuses to overwrite.
"""
import json, os, sys
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
from reference_convergence import FILES, MODELS, NAMES, PROMPTS

LANGS = ["es", "ca", "gl", "de", "nl", "af"]   # es first: English comes from its sample
MIN_COMET, N, SEED = 0.85, 50, 42
OUT = "references-gemma3"
if os.path.exists(os.path.join(OUT, "contrastive_vectors.npz")):
    sys.exit("output exists")
os.makedirs(OUT, exist_ok=True)
name, revision = MODELS["gemma3"]
tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map="auto",
                                             attn_implementation="eager", low_cpu_mem_usage=True).eval()
device = next(model.parameters()).device


def sample(code):
    path = FILES["gemma3"].format(code=code, name=NAMES[code])
    df = pd.read_csv(path)
    df = df[df["split"] == "reference"]
    good = df[df["comet_kiwi"] >= MIN_COMET].reset_index(drop=True)
    print(f"{code}: {len(good)}/{len(df)} reference sentences pass COMET-Kiwi >= {MIN_COMET}", flush=True)
    if len(good) < N:
        sys.exit(f"{code}: only {len(good)} pass, {N} needed")
    s = good.sample(n=N, random_state=SEED)
    s[["sentence", "translation", "comet_kiwi"]].to_csv(os.path.join(OUT, "sampled_" + os.path.basename(path)), index=False)
    return s["sentence"].tolist(), s["translation"].tolist()


def reference(texts, template):
    states = []
    for t in texts:
        inputs = tokenizer(template.format(sentence=t), return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.inference_mode():
            out = model(input_ids=inputs["input_ids"], output_hidden_states=True, use_cache=False)
        states.append(np.stack([h[0].float().mean(dim=0).cpu().numpy() for h in out.hidden_states]))
    ref = np.stack(states).mean(axis=0).astype(np.float32)
    return ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8)


samples = {c: sample(c) for c in LANGS}
en_ref = reference(samples["es"][0], PROMPTS["en"])
print("English reference", en_ref.shape, flush=True)
vecs, sims, pairs = {}, {}, {}
for code in LANGS:
    target = reference(samples[code][1], PROMPTS[code])
    v = target - en_ref
    vecs[f"v_{code}"] = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    sims[code] = [float(np.dot(en_ref[i], target[i])) for i in range(len(en_ref))]
    pairs[code] = {"language": NAMES[code], "cosine_sim_by_layer": sims[code], "n_sentences": N,
                   "min_comet": MIN_COMET, "seed": SEED}
    print("done", code, "lowest cosine to English", round(min(sims[code]), 4), flush=True)
json.dump(pairs, open(os.path.join(OUT, "reference_pairs.json"), "w"))
np.savez(os.path.join(OUT, "contrastive_vectors.npz"), en_ref=en_ref, **vecs,
         **{f"cosine_sim_{c}": np.array(s) for c, s in sims.items()},
         language_codes=np.array(LANGS), language_names=np.array([NAMES[c] for c in LANGS]))
print("REFS_DONE", OUT, en_ref.shape)
