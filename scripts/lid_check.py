#!/usr/bin/env python3
"""Language-ID check: fastText on every output, simple rules, a blinded
hand-labelling sheet, and an input file for an optional LLM judge.

Check files:
  python lid_check.py check --out lid_check translations/llama/*.csv
Score the sheet after filling in its two label columns:
  python lid_check.py score --out lid_check

This script calls no LLM. judge_input.jsonl is only an export.
Needs fasttext and huggingface_hub (use numpy<2 with fasttext).
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import sys

csv.field_size_limit(10**9)

CODES = {"es": "spa_Latn", "ca": "cat_Latn", "gl": "glg_Latn",
         "de": "deu_Latn", "nl": "nld_Latn", "af": "afr_Latn",
         "ru": "rus_Cyrl", "uk": "ukr_Cyrl", "be": "bel_Cyrl"}
NAMES = {"spanish": "es", "catalan": "ca", "galician": "gl",
         "german": "de", "dutch": "nl", "afrikaans": "af",
         "russian": "ru", "ukrainian": "uk", "belarusian": "be"}
LOW_CONFIDENCE = 0.70
NOTE = re.compile(r"\(\s*(note|nota)\b|\bnote:|i'm not sure|could you please|"
                  r"here is the translation|translation:", re.I)
CHAR_LOOP = re.compile(r"(.{3,30}?)\1{4,}")
FLAGS = ["empty", "off_target", "low_confidence", "extra_note",
         "repetition", "multiline", "copied_source"]


def language_from_name(path):
    name = os.path.basename(path).lower()
    match = re.match(r"([a-z]{2})_ablate_", name) or re.match(r"translations_([a-z]+)_", name)
    if match:
        key = NAMES.get(match.group(1), match.group(1))
        if key in CODES:
            return key
    sys.exit(f"Cannot infer the target language from {name}")


def normalise(text):
    return " ".join(text.lower().split())


def repeated(text):
    """A short character loop, or one word trigram occurring four or more times."""
    if CHAR_LOOP.search(text):
        return True
    words = text.lower().split()
    grams = collections.Counter(zip(words, words[1:], words[2:]))
    return bool(grams) and max(grams.values()) >= 4


def rule_flags(source, output, label, confidence, code):
    clean = normalise(output)
    return {
        "empty": not clean,
        "off_target": label != code,
        "low_confidence": confidence < LOW_CONFIDENCE,
        "extra_note": bool(NOTE.search(output)),
        "repetition": repeated(output),
        "multiline": "\n" in output.strip(),
        "copied_source": bool(clean) and clean == normalise(source),
    }


def load_model():
    import fasttext
    from huggingface_hub import hf_hub_download
    return fasttext.load_model(
        hf_hub_download("facebook/fasttext-language-identification", "model.bin"))


def read_file(path, model):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []
    columns = rows[0].keys()
    out_col = next((c for c in ("generated", "translation") if c in columns), None)
    src_col = next((c for c in ("sentence", "source") if c in columns), None)
    if not out_col or not src_col:
        sys.exit(f"{path}: need an output and a source column, found {list(columns)}")
    lang = language_from_name(path)
    # Drop malformed rows that have no source sentence.
    rows = [(i, r) for i, r in enumerate(rows) if (r.get(src_col) or "").strip()]
    outputs = [r.get(out_col) or "" for _, r in rows]
    labels, probs = model.predict([" ".join(o.split()) for o in outputs])
    results = []
    for (index, row), output, label, prob in zip(rows, outputs, labels, probs):
        empty = not output.strip()
        predicted = "empty" if empty else label[0].replace("__label__", "")
        confidence = 0.0 if empty else float(prob[0])
        source = row[src_col]
        flags = rule_flags(source, output, predicted, confidence, CODES[lang])
        results.append({
            "file": path, "row": index, "target": lang, "source": source,
            "output": output, "lid": predicted, "confidence": round(confidence, 4),
            **{name: int(value) for name, value in flags.items()},
            "flagged": int(any(flags.values())),
        })
    return results


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def draw(rows, size, rng):
    """Half flagged and half unflagged, topped up if either group is short."""
    flagged = [r for r in rows if r["flagged"]]
    clean = [r for r in rows if not r["flagged"]]
    rng.shuffle(flagged)
    rng.shuffle(clean)
    n_flagged = min(len(flagged), max(size // 2, size - len(clean)))
    sample = flagged[:n_flagged] + clean[:size - n_flagged]
    rng.shuffle(sample)
    return sample


def check(args):
    sheet = os.path.join(args.out, "hand_label_sheet.csv")
    if os.path.exists(sheet):
        sys.exit(f"{sheet} exists. Use a new --out folder so labels are not overwritten.")
    files = [f for f in args.files if not f.endswith("_scored_scored.csv")]
    model = load_model()
    rows, summary = [], []
    for path in files:
        part = read_file(path, model)
        if not part:
            continue
        rows += part
        n = len(part)
        entry = {"file": path, "target": part[0]["target"], "n": n,
                 "target_share": sum(r["lid"] == CODES[r["target"]] for r in part) / n,
                 "english_share": sum(r["lid"] == "eng_Latn" for r in part) / n}
        entry.update({f"{f}_share": sum(r[f] for r in part) / n for f in FLAGS + ["flagged"]})
        summary.append(entry)
        print(f"{path}: n={n} target={entry['target_share']:.3f} "
              f"english={entry['english_share']:.3f} flagged={entry['flagged_share']:.3f}")
    if not rows:
        sys.exit("No rows read.")

    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "lid_summary.csv"), summary, list(summary[0]))
    write_csv(os.path.join(args.out, "lid_rows.csv"), rows, list(rows[0]))

    rng = random.Random(args.seed)
    sample = draw(rows, args.sample, rng)
    for number, row in enumerate(sample):
        row["id"] = f"s{number:04d}"
    # The sheet hides the file (and so the condition) and the automatic labels.
    write_csv(sheet, [{**r, "human_in_target": "", "human_problem": ""} for r in sample],
              ["id", "target", "source", "output", "human_in_target", "human_problem"])
    write_csv(os.path.join(args.out, "hand_label_key.csv"), sample,
              ["id", "file", "row", "lid", "confidence", "flagged"] + FLAGS)

    flagged = [r for r in rows if r["flagged"]]
    clean = [r for r in rows if not r["flagged"]]
    rng.shuffle(clean)
    judged = flagged + clean[:args.judge_clean]
    rng.shuffle(judged)
    with open(os.path.join(args.out, "judge_input.jsonl"), "w", encoding="utf-8") as j, \
         open(os.path.join(args.out, "judge_key.csv"), "w", newline="", encoding="utf-8") as k:
        key = csv.writer(k)
        key.writerow(["id", "file", "row"])
        for number, row in enumerate(judged):
            ident = f"j{number:06d}"
            j.write(json.dumps({"id": ident, "target": row["target"],
                                "source": row["source"], "output": row["output"]},
                               ensure_ascii=False) + "\n")
            key.writerow([ident, row["file"], row["row"]])
    print(f"\n{len(rows)} rows, {len(flagged)} flagged. Sheet: {len(sample)} rows. "
          f"Judge export: {len(judged)} rows. Output folder: {args.out}")


def score(args):
    def read(name):
        with open(os.path.join(args.out, name), newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    key = {r["id"]: r for r in read("hand_label_key.csv")}
    counts = collections.Counter()
    skipped = 0
    for row in read("hand_label_sheet.csv"):
        human = row["human_in_target"].strip().lower()
        if human not in ("yes", "no"):
            skipped += 1
            continue
        auto = key[row["id"]]
        group = "flagged" if auto["flagged"] == "1" else "unflagged"
        auto_target = "yes" if auto["off_target"] == "0" else "no"
        counts[(group, human, auto_target)] += 1
    for group in ("flagged", "unflagged"):
        total = sum(v for k, v in counts.items() if k[0] == group)
        if not total:
            continue
        agree = counts[(group, "yes", "yes")] + counts[(group, "no", "no")]
        print(f"{group}: n={total}, fastText agrees with human on {agree / total:.3f}")
        for human in ("yes", "no"):
            for auto in ("yes", "no"):
                print(f"  human={human} fastText={auto}: {counts[(group, human, auto)]}")
    print(f"Unlabelled or invalid rows: {skipped}")
    print("Groups are sampled at different rates: do not pool them into one accuracy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("check")
    one.add_argument("files", nargs="+")
    one.add_argument("--out", required=True)
    one.add_argument("--sample", type=int, default=150)
    one.add_argument("--judge-clean", type=int, default=200)
    one.add_argument("--seed", type=int, default=42)
    two = sub.add_parser("score")
    two.add_argument("--out", required=True)
    args = parser.parse_args()
    check(args) if args.command == "check" else score(args)


if __name__ == "__main__":
    main()
