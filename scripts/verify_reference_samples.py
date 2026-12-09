#!/usr/bin/env python3
"""Recover the sentences behind the Llama and Qwen references, and prove it.

Redraws the sample (COMET-Kiwi >= 0.85, 50 rows, pandas seed 42), recomputes each
raw reference the way extract-ref.py does, and compares it with the saved one.
A lowest-layer cosine close to 1 shows the sample is the one that was used.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from reference_convergence import FILES, LANGS, MODELS, NAMES, PROMPTS, unit

REFERENCE_DIR = {"llama": "references-llama", "qwen": "references-qwen"}
MATCH = 0.9999

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=REFERENCE_DIR)
parser.add_argument("--output_dir", default="reference_samples")
args = parser.parse_args()

os.environ.setdefault("HF_HOME", os.path.join(
    os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

with open(os.path.join(REFERENCE_DIR[args.model], "reference_pairs.json")) as handle:
    saved = json.load(handle)

name, revision = MODELS[args.model]
tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    name, revision=revision, dtype=torch.bfloat16, device_map="auto",
    attn_implementation="eager", low_cpu_mem_usage=True).eval()
device = next(model.parameters()).device


def reference(sentences, code):
    states = []
    for sentence in sentences:
        inputs = tokenizer(PROMPTS[code].format(sentence=sentence), return_tensors="pt",
                           truncation=True, max_length=256).to(device)
        with torch.inference_mode():
            output = model(**inputs, output_hidden_states=True, use_cache=False)
        states.append(np.stack(
            [h[0].float().mean(dim=0).cpu().numpy() for h in output.hidden_states]))
    return unit(np.stack(states).mean(axis=0))


os.makedirs(args.output_dir, exist_ok=True)
results = {}
for code in LANGS:
    frame = pd.read_csv(FILES[args.model].format(code=code, name=NAMES[code]))
    source = "sentence" if "sentence" in frame.columns else "source"
    good = frame[frame["comet_kiwi"] >= 0.85].reset_index(drop=True)
    sample = good.sample(n=min(50, len(good)), random_state=42)
    sample.rename(columns={source: "sentence"})[
        ["sentence", "translation", "comet_kiwi"]].to_csv(
        os.path.join(args.output_dir, f"{args.model}_{code}.csv"), index=False)
    target = reference(sample["translation"].astype(str), code)
    results[code] = float((target * np.array(saved[code]["target_ref"])).sum(axis=1).min())
    if code == "es":
        english = reference(sample[source].astype(str), "en")
        results["en"] = float((english * np.array(saved[code]["en_ref"])).sum(axis=1).min())

for code, value in results.items():
    print(f"RESULT {args.model} {code}: lowest-layer cosine {value:.6f} "
          f"{'MATCH' if value >= MATCH else 'NO MATCH'}")
with open(os.path.join(args.output_dir, f"{args.model}_match.json"), "w") as handle:
    json.dump(results, handle, indent=2)
