#!/usr/bin/env python3
"""FLORES+ devtest English->X translation, no ablation, then COMET scoring.
Same chat prompt style, greedy decoding and model revisions as the ablation runs.
Scores: COMET-Kiwi (wmt22-cometkiwi-da, reference-free, our main metric) and
wmt22-comet-da (uses the FLORES+ reference). Never overwrites an output file."""
import argparse, datetime, glob, json, os
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("SCRATCH", "~"), "hf_cache"))
import pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from comet import load_from_checkpoint

MODELS = {
 "llama":   ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
 "apertus": ("swiss-ai/Apertus-8B-Instruct-2509", "b946d40447b2b597999b9c86d44bee0b452c919f"),
 "qwen":    ("Qwen/Qwen3-8B", None),
}
LANGS = {"es": ("spa_Latn", "Spanish"), "ca": ("cat_Latn", "Catalan"), "gl": ("glg_Latn", "Galician"),
         "de": ("deu_Latn", "German"), "nl": ("nld_Latn", "Dutch"), "af": ("afr_Latn", "Afrikaans"),
         "ru": ("rus_Cyrl", "Russian"), "uk": ("ukr_Cyrl", "Ukrainian"), "be": ("bel_Cyrl", "Belarusian")}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=MODELS)
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--max_new_tokens", type=int, default=256)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

def rd(code):
    return [json.loads(l)["text"] for l in open(os.path.join(a.data_dir, f"{code}.jsonl"))]
src = rd("eng_Latn")
if a.limit: src = src[:a.limit]

mid, rev = MODELS[a.model]
tok = AutoTokenizer.from_pretrained(mid, revision=rev); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda").eval()

def prompt(s, name):
    m = [{"role": "user", "content": f"Translate the following English sentence into {name}. Reply with the translation only.\n\n{s}"}]
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False, date_string="26 Jul 2024")

gen_files = {}
for l, (code, name) in LANGS.items():
    out = os.path.join(a.out_dir, f"flores_{a.model}_{l}.csv")
    gen_files[l] = out
    if os.path.exists(out): continue
    ref = rd(code)[:len(src)]
    order = sorted(range(len(src)), key=lambda i: len(src[i]))  # length-sorted batches
    hyp = [None] * len(src)
    for i in range(0, len(order), a.batch_size):
        idx = order[i:i+a.batch_size]
        enc = tok([prompt(src[j], name) for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, t in zip(idx, tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            hyp[j] = t.strip()
    pd.DataFrame({"idx": range(len(src)), "source": src, "reference": ref, "generated": hyp}).to_csv(out, index=False)
    print("generated", a.model, l, flush=True)
del model; torch.cuda.empty_cache()

def ckpt(n): return glob.glob(os.path.join(os.environ["SCRATCH"], f"hf_cache/hub/models--Unbabel--{n}/snapshots/*/checkpoints/model.ckpt"))[0]
kiwi, da = load_from_checkpoint(ckpt("wmt22-cometkiwi-da")), load_from_checkpoint(ckpt("wmt22-comet-da"))
rows = []
for l, f in gen_files.items():
    df = pd.read_csv(f); df["generated"] = df["generated"].fillna("").astype(str)
    mt = [m if m.strip() else "." for m in df.generated]
    df["comet_kiwi"] = kiwi.predict([{"src": s, "mt": m} for s, m in zip(df.source, mt)], batch_size=32, gpus=1, progress_bar=False).scores
    df["comet_da"] = da.predict([{"src": s, "mt": m, "ref": r} for s, m, r in zip(df.source, mt, df.reference)], batch_size=32, gpus=1, progress_bar=False).scores
    df.to_csv(f.replace(".csv", "_scored.csv"), index=False)
    rows.append({"model": a.model, "lang": l, "n": len(df), "comet_kiwi": df.comet_kiwi.mean(), "comet_da": df.comet_da.mean()})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, f"flores_summary_{a.model}.csv"), index=False)
