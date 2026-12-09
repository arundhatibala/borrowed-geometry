#!/usr/bin/env python3
"""Layer selection by the thesis rule, on the held-out layer-selection sentences.

For Galician (with es, ca) and Afrikaans (with nl, de):
  1. hidden states of the saved TRANSLATION text, averaged over its tokens
  2. mean |h . v| per hidden-state index, v the unit direction of the other language
  3. keep indices in the second half with mean_abs >= mean + sigma * std
     (mean and sample std taken over the candidate indices)
  4. family set = intersection of its two pairs; if empty, the es (Romance) or
     nl (Germanic) pair's set

Hidden-state index i is the output of block i-1, so ablate blocks index-1.
The last index is excluded by default: Hugging Face returns it after the final
normalisation, which a hook on the last block does not see.
"""
import argparse
import json
import os
import sys

import numpy as np

FAMILIES = {"romance": ("gl", ["es", "ca"], "es"),
            "germanic": ("af", ["nl", "de"], "nl")}
VECTORS = {"llama": "references-llama", "apertus": "references-apertus-50",
           "qwen": "references-qwen", "gemma3": "references-gemma3"}


def pick(mean_abs, sigma, include_final):
    """mean_abs: one value per hidden-state index 0..n_blocks."""
    n_blocks = len(mean_abs) - 1
    last = n_blocks if include_final else n_blocks - 1
    candidates = np.arange(n_blocks // 2, last + 1)
    values = np.asarray(mean_abs)[candidates]
    threshold = values.mean() + sigma * values.std(ddof=1)
    return [int(i) for i in candidates[values >= threshold]]


def select(curves, sigma, include_final):
    result = {}
    for family, (_, axes, fallback) in FAMILIES.items():
        pairs = {a: pick(curves[family][a], sigma, include_final) for a in axes}
        common = sorted(set.intersection(*[set(v) for v in pairs.values()]))
        indices = common or pairs[fallback]
        result[family] = {
            "pairs": pairs, "used_fallback": not common,
            "hidden_state_indices": indices,
            "blocks_to_ablate": [i - 1 for i in indices]}
    return result


def selftest():
    curve = [0.0] * 9
    curve[5], curve[7], curve[8] = 10.0, 9.0, 100.0
    assert pick(curve, 0.25, False) == [5, 7], pick(curve, 0.25, False)
    assert pick(curve, 0.25, True) == [8]
    other = [0.0] * 9
    other[6] = 5.0
    curves = {"romance": {"es": curve, "ca": curve}, "germanic": {"nl": curve, "de": other}}
    out = select(curves, 0.25, False)
    assert out["romance"]["blocks_to_ablate"] == [4, 6]
    assert out["germanic"]["used_fallback"] and out["germanic"]["hidden_state_indices"] == [5, 7]
    print("selftest passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=VECTORS)
    parser.add_argument("--sentence_list", default="splits/layer_selection.csv")
    parser.add_argument("--output_dir", default="layer_selection_v2")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.model:
        parser.error("--model is required")
    out_path = os.path.join(args.output_dir, f"{args.model}.json")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists")

    os.environ.setdefault("HF_HOME", os.path.join(
        os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from reference_convergence import FILES, MODELS, NAMES

    wanted = set(pd.read_csv(args.sentence_list)["sentence"].astype(str).str.strip())
    vectors = np.load(os.path.join(VECTORS[args.model], "contrastive_vectors.npz"))
    name, revision = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="eager", low_cpu_mem_usage=True).eval()
    device = next(model.parameters()).device

    curves, rows = {}, []
    for family, (lang, axes, _) in FAMILIES.items():
        frame = pd.read_csv(FILES[args.model].format(code=lang, name=NAMES[lang]))
        column = "sentence" if "sentence" in frame.columns else "source"
        frame = frame.dropna(subset=[column, "translation"])
        frame["_s"] = frame[column].astype(str).str.strip()
        frame = frame[frame["_s"].isin(wanted)].drop_duplicates("_s")
        if len(frame) != len(wanted):
            sys.exit(f"{lang}: {len(frame)} of {len(wanted)} sentences found")
        states = []
        for text in frame["translation"].astype(str):
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                               max_length=256).to(device)
            with torch.inference_mode():
                output = model(**inputs, output_hidden_states=True, use_cache=False)
            states.append(np.stack(
                [h[0].float().mean(dim=0).cpu().numpy() for h in output.hidden_states]))
        states = np.stack(states)
        print(f"{lang}: {states.shape}", flush=True)
        curves[family] = {}
        for axis in axes:
            v = vectors[f"v_{axis}"]
            v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
            mean_abs = np.abs((states * v[None]).sum(axis=2)).mean(axis=0)
            curves[family][axis] = [float(x) for x in mean_abs]
            rows += [{"model": args.model, "source_lang": lang, "axis_lang": axis,
                      "layer": i, "mean_abs_proj": float(x)}
                     for i, x in enumerate(mean_abs)]

    result = {
        "model": args.model, "revision": revision, "n_sentences": len(wanted),
        "primary": {"sigma": 0.25, "include_final": False,
                    "families": select(curves, 0.25, False)},
        "sensitivity": [
            {"sigma": s, "include_final": f, "families": select(curves, s, f)}
            for s, f in [(0.5, False), (0.25, True), (0.5, True)]]}
    os.makedirs(args.output_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(args.output_dir, f"{args.model}_projections.csv"), index=False)
    with open(out_path, "w") as handle:
        json.dump(result, handle, indent=2)
    for run in [result["primary"], *result["sensitivity"]]:
        for family, r in run["families"].items():
            print(f"RESULT {args.model} sigma={run['sigma']} final={run['include_final']} "
                  f"{family}: pairs={r['pairs']} indices={r['hidden_state_indices']} "
                  f"blocks={r['blocks_to_ablate']} fallback={r['used_fallback']}")


if __name__ == "__main__":
    main()
