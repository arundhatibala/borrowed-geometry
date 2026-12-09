#!/usr/bin/env python3
"""Split the shared sentences into reference, layer-selection and evaluation sets.

reference        union of every sentence behind any model's directions
                 (a sentence used for one language or model is excluded for all)
layer_selection  the next N sentences in a seeded hash order
evaluation       all remaining sentences

Refuses to run unless the recovered Llama and Qwen samples were verified.
Standard library only. Run from thesis-final.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys

csv.field_size_limit(10**9)

TRANSLATIONS = ["translations/llama/translations_*_llama-3.1-8b_scored.csv",
                "translations/apertus/translations_*_apertus-8b-instruct-2509.csv",
                "translations/qwen/translations_*_qwen3-8b.csv"]
REFERENCE_SAMPLES = {"llama": "reference_samples/llama_*.csv",
                     "qwen": "reference_samples/qwen_*.csv",
                     "apertus": "references-apertus-50/sampled_*.csv"}
MATCH = 0.9999


def sentences(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    column = "sentence" if "sentence" in rows[0] else "source"
    return {(row[column] or "").strip() for row in rows} - {""}


def order_key(seed, sentence):
    """The same ordering as ablation_chat.py."""
    return hashlib.sha256(f"{seed}\x00{sentence}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layer_n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="splits")
    args = parser.parse_args()
    if os.path.exists(args.output_dir):
        sys.exit(f"{args.output_dir} exists")

    for model in ("llama", "qwen"):
        path = f"reference_samples/{model}_match.json"
        if not os.path.exists(path):
            sys.exit(f"{path} missing: run verify_reference_samples.py")
        with open(path) as handle:
            cosines = json.load(handle)
        failed = {k: v for k, v in cosines.items() if v < MATCH}
        if failed or len(cosines) != 7:
            sys.exit(f"{model}: reference sample not verified: {failed or cosines}")

    files = [f for pattern in TRANSLATIONS for f in sorted(glob.glob(pattern))]
    if len(files) != 18:
        sys.exit(f"Expected 18 translation files, found {len(files)}")
    shared = set.intersection(*(sentences(f) for f in files))

    reference = set()
    for model, pattern in REFERENCE_SAMPLES.items():
        found = sorted(glob.glob(pattern))
        if len(found) != 6:
            sys.exit(f"{model}: expected 6 sample files, found {len(found)}")
        for path in found:
            reference |= sentences(path)

    remaining = sorted(shared - reference, key=lambda s: order_key(args.seed, s))
    if len(remaining) <= args.layer_n:
        sys.exit("Not enough sentences left")
    sets = {"reference": sorted(reference, key=lambda s: order_key(args.seed, s)),
            "layer_selection": remaining[:args.layer_n],
            "evaluation": remaining[args.layer_n:]}

    assert not set(sets["layer_selection"]) & set(sets["evaluation"])
    assert not reference & set(sets["layer_selection"] + sets["evaluation"])

    os.makedirs(args.output_dir)
    manifest = {"seed": args.seed, "shared_sentences": len(shared),
                "reference_not_in_shared": len(reference - shared), "sets": {}}
    for name, items in sets.items():
        with open(os.path.join(args.output_dir, f"{name}.csv"), "w", newline="",
                  encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sentence"])
            writer.writerows([[s] for s in items])
        manifest["sets"][name] = {
            "n": len(items),
            "id": hashlib.sha256("\x00".join(items).encode()).hexdigest()[:12]}
    with open(os.path.join(args.output_dir, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))
    print("No overlap between reference, layer_selection and evaluation.")


if __name__ == "__main__":
    main()
