#!/usr/bin/env python3
"""Report of the LLM judge on the full-run sample (judge_full/) -> judge_full/judge_full_report.csv.

Joins judge_output.jsonl with judge_key.csv (group, model, direction, alpha, fastText in-target flag).
Groups: real_off (fastText says off target), real_in (fastText says in target), random (random control, alpha 1.0).
Agreement is not accuracy: the judge is a model, not a human.
"""
import collections, json, os
import pandas as pd

D = "judge_full"
key = pd.read_csv(os.path.join(D, "judge_key.csv"))
rows = []
for line in open(os.path.join(D, "judge_output.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    v = r["verdict"] or {}
    rows.append({"id": r["id"], "parsed": r["verdict"] is not None, "judge_in_target": v.get("in_target"),
                 "mixed": v.get("mixed"), "extra_text": v.get("extra_text"), "is_translation": v.get("is_translation"),
                 "main_language": v.get("main_language"), "judge_model": r["judge_model"]})
j = key.merge(pd.DataFrame(rows), on="id")
print("judge model(s):", sorted(j["judge_model"].unique()), "| cases judged:", len(j), "of", len(key))
out = []
for (group, model, gen, axis, alpha), g in j.groupby(["group", "model", "gen", "axis", "alpha"]):
    p = g[g["parsed"]]
    out.append(dict(group=group, model=model, gen=gen, axis=axis, alpha=alpha, n=len(g), unparsed=int((~g["parsed"]).sum()),
                    judge_in_target=p["judge_in_target"].astype(float).mean(), fasttext_in_target=g["fasttext_in_target"].mean(),
                    agree=(p["judge_in_target"].astype(bool) == p["fasttext_in_target"].astype(bool)).mean(),
                    mixed=p["mixed"].astype(float).mean(), extra_text=p["extra_text"].astype(float).mean(),
                    not_translation=(~p["is_translation"].astype(bool)).mean(),
                    top_languages=str(collections.Counter(p["main_language"]).most_common(2))))
pd.DataFrame(out).to_csv(os.path.join(D, "judge_full_report.csv"), index=False)
for group, text in (("real_off", "fastText says OFF target: share the judge says IS in target (fastText false alarms)"),
                    ("real_in", "fastText says IN target: share the judge says NOT in target (fastText misses)"),
                    ("random", "random control (alpha 1.0): share the judge says in target")):
    s = j[(j["group"] == group) & j["parsed"]]
    f = (lambda x: 1 - x.astype(float).mean()) if group == "real_in" else (lambda x: x.astype(float).mean())
    print("\n==", text)
    print(s.groupby(["model", "gen", "axis", "alpha"])["judge_in_target"].apply(f).round(2).unstack("alpha").to_string())
    if group == "real_off":
        print("main language the judge names for these outputs (top 4 per model):")
        print(s.groupby("model")["main_language"].value_counts(normalize=True).groupby(level=0).head(4).round(2).to_string())
print("\nunparsed verdicts:", int((~j["parsed"]).sum()))
