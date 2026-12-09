#!/usr/bin/env python3
"""How many reference sentences give a stable language direction?

Follows extract-ref.py: neutral continuation prompt in each language, hidden
states averaged over tokens and then sentences, each reference l2-normalised,
direction = normalised (language reference - English reference).

Differs from it in the sentence pool: a COMET-Kiwi cutoff leaves almost no
German sentences, so every language uses its top POOL translations by score.

Two measures per layer and size N, averaged over random draws:
  split   cosine between directions from two DISJOINT sets of N sentences
  vs_all  cosine between a direction from N sentences and from the whole pool
          (optimistic, because the N are part of the pool)
"""
import argparse
import os
import sys

import numpy as np

LANGS = ["es", "ca", "gl", "de", "nl", "af"]
NAMES = {"es": "spanish", "ca": "catalan", "gl": "galician",
         "de": "german", "nl": "dutch", "af": "afrikaans"}
PROMPTS = {
    "de": "Vervollständige den folgenden Satz: {sentence}",
    "nl": "Maak de volgende zin af: {sentence}",
    "af": "Voltooi die volgende sin: {sentence}",
    "es": "Continúa la siguiente oración: {sentence}",
    "ca": "Continua la frase següent: {sentence}",
    "gl": "Continúa a seguinte oración: {sentence}",
    "en": "Continue the following sentence: {sentence}",
}
FILES = {
    "llama": "translations/llama/translations_{code}_llama-3.1-8b_scored.csv",
    "apertus": "translations/apertus/translations_{name}_apertus-8b-instruct-2509.csv",
    "qwen": "translations/qwen/translations_{name}_qwen3-8b.csv",
    "gemma3": "translations/gemma3/translations_{name}_gemma-3-12b-it.csv",
}
MODELS = {
    "llama": ("meta-llama/Llama-3.1-8B-Instruct",
              "0e9e39f249a16976918f6564b8830bc894c89659"),
    "apertus": ("swiss-ai/Apertus-8B-Instruct-2509",
                "b946d40447b2b597999b9c86d44bee0b452c919f"),
    "qwen": ("Qwen/Qwen3-8B", None),
    "gemma3": ("google/gemma-3-12b-it",
              "96b6f1eccf38110c56df3a15bffe176da04bfd80"),
}


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def direction(lang, english):
    """lang, english: (sentences, layers, hidden). Returns (layers, hidden)."""
    return unit(unit(lang.mean(axis=0)) - unit(english.mean(axis=0)))


def analyse(lang, english, sizes, draws, rng):
    full = direction(lang, english)
    rows = []
    for n in sizes:
        split, versus = [], []
        for _ in range(draws):
            i, j = rng.permutation(len(lang)), rng.permutation(len(english))
            a = direction(lang[i[:n]], english[j[:n]])
            versus.append((a * full).sum(axis=1))
            if 2 * n <= min(len(lang), len(english)):
                b = direction(lang[i[n:2 * n]], english[j[n:2 * n]])
                split.append((a * b).sum(axis=1))
        split = np.mean(split, axis=0) if split else np.full(len(full), np.nan)
        for layer, (s, v) in enumerate(zip(split, np.mean(versus, axis=0))):
            rows.append({"n": n, "layer": layer, "split": float(s), "vs_all": float(v)})
    return rows


def selftest():
    rng = np.random.default_rng(0)
    english = rng.normal(0, 1, (80, 3, 16)).astype(np.float32) + 2
    lang = rng.normal(0, 1, (80, 3, 16)).astype(np.float32) - 2
    rows = analyse(lang, english, [5, 20, 40], 5, rng)
    by_n = {n: np.mean([r["split"] for r in rows if r["n"] == n]) for n in (5, 20, 40)}
    assert by_n[5] < by_n[40] <= 1.0001, by_n
    print("selftest passed", {k: round(float(v), 4) for k, v in by_n.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--pool", type=int, default=400)
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200])
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--output_dir", default="reference_convergence")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.model:
        parser.error("--model is required")
    out = os.path.join(args.output_dir, f"{args.model}.csv")
    if os.path.exists(out):
        sys.exit(f"{out} exists")

    os.environ.setdefault("HF_HOME", os.path.join(
        os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = MODELS[args.model]
    pools = {}
    for code in LANGS:
        df = pd.read_csv(FILES[args.model].format(code=code, name=NAMES[code]))
        source = "sentence" if "sentence" in df.columns else "source"
        df = df.dropna(subset=["comet_kiwi", source, "translation"])
        top = df.sort_values("comet_kiwi", ascending=False).head(args.pool)
        pools[code] = top["translation"].astype(str).tolist()
        print(f"{code}: {len(top)} sentences, COMET-Kiwi "
              f"{top['comet_kiwi'].min():.3f}-{top['comet_kiwi'].max():.3f}")
        if code == "es":
            pools["en"] = top[source].astype(str).tolist()

    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="eager", low_cpu_mem_usage=True).eval()
    device = next(model.parameters()).device

    def extract(code):
        states = []
        for sentence in pools[code]:
            inputs = tokenizer(PROMPTS[code].format(sentence=sentence),
                               return_tensors="pt", truncation=True,
                               max_length=256).to(device)
            with torch.inference_mode():
                output = model(**inputs, output_hidden_states=True, use_cache=False)
            states.append(torch.stack(
                [h[0].float().mean(dim=0) for h in output.hidden_states]).cpu().numpy())
        print(f"extracted {code}", flush=True)
        return np.stack(states)

    english = extract("en")
    rng = np.random.default_rng(args.seed)
    rows = []
    for code in LANGS:
        for row in analyse(extract(code), english, args.sizes, args.draws, rng):
            rows.append({"model": args.model, "lang": code, "pool": args.pool, **row})
    os.makedirs(args.output_dir, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)

    # Summary over the last quarter of layers, where ablation is applied.
    late = table[table.layer >= int(0.75 * table.layer.max())]
    for measure in ("split", "vs_all"):
        print(f"\n{args.model}: {measure}, minimum over late layers")
        print(late.groupby(["lang", "n"])[measure].min().unstack().round(4).to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
