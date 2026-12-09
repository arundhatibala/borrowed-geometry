#!/usr/bin/env python3
"""Belebele zero-shot multiple choice: one prompt per question, the answer is the
letter (A-D) with the highest next-token logit. Same model revisions as the
ablation runs. Writes one CSV of per-question predictions per model and language."""
import argparse, datetime, json, os
os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("SCRATCH", "~"), "hf_cache"))
import pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
 "llama":   ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
 "apertus": ("swiss-ai/Apertus-8B-Instruct-2509", "b946d40447b2b597999b9c86d44bee0b452c919f"),
 "qwen":    ("Qwen/Qwen3-8B", None),
}
FILES = {"en": "eng_Latn", "es": "spa_Latn", "ca": "cat_Latn", "de": "deu_Latn",
         "nl": "nld_Latn", "af": "afr_Latn", "ru": "rus_Cyrl", "uk": "ukr_Cyrl"}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=MODELS)
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--langs", default=",".join(FILES))
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()

mid, rev = MODELS[a.model]
tok = AutoTokenizer.from_pretrained(mid, revision=rev); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda").eval()
letter_ids = [tok.encode(l, add_special_tokens=False)[-1] for l in "ABCD"]
assert len(set(letter_ids)) == 4

def prompt(r):
    body = (f"Passage: {r['flores_passage']}\n\nQuestion: {r['question']}\n"
            f"A. {r['mc_answer1']}\nB. {r['mc_answer2']}\nC. {r['mc_answer3']}\nD. {r['mc_answer4']}\n\n"
            "Answer with only the letter (A, B, C or D) of the correct answer.")
    m = [{"role": "user", "content": body}]
    s = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False, date_string="26 Jul 2024")
    return s

os.makedirs(a.out_dir, exist_ok=True)
for lang in a.langs.split(","):
    out = os.path.join(a.out_dir, f"belebele_{a.model}_{lang}.csv")
    if os.path.exists(out): continue
    rows = [json.loads(l) for l in open(os.path.join(a.data_dir, f"{FILES[lang]}.jsonl"))]
    if a.limit: rows = rows[:a.limit]
    preds = []
    for i in range(0, len(rows), a.batch_size):
        b = rows[i:i+a.batch_size]
        enc = tok([prompt(r) for r in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            lg = model(**enc).logits[:, -1, :][:, letter_ids]
        preds += lg.argmax(-1).tolist()
    df = pd.DataFrame({"q": [r["question_number"] for r in rows], "link": [r["link"] for r in rows],
                       "gold": [int(r["correct_answer_num"]) - 1 for r in rows], "pred": preds})
    df["correct"] = (df.gold == df.pred).astype(int)
    df.to_csv(out, index=False)
    print(a.model, lang, "acc", round(df.correct.mean(), 4), flush=True)
