#!/usr/bin/env python3
"""Minimal pairs from FLORES+ -> grammar_pairs/flores_pairs.tsv (+ sample for reading).

correct = the professional FLORES+ reference translation; wrong = the same sentence with ONE change made by a rule;
english = the aligned English sentence (used in the translation prompt). No sentence is written by hand.
One change per sentence (the first place the rule applies). Up to 200 sentences per pattern, seed 42.

shared with the relative:
  gl  determiner gender   unha<->un, os<->as              (agreement, as in Spanish)
  gl  verb number         son->é, están->está, eran->era, foron->foi
  af  om ... te           delete "te" after "om"          (infinitive, as in Dutch)
  af  verb second         after an opening time/place phrase, swap finite verb and subject pronoun
different from the relative (the wrong form is the relative-like one):
  gl  preposition contraction   no->en o, na->en a, co->con o, coa->con a, polo->por o, pola->por a, do->de o,
                                da->de a, nun->en un, nunha->en unha
  gl  pronoun after verb        atópase->se atopa (only accented verb + se)
  af  double negation           delete the closing "nie"
Rules are mechanical and not checked by a speaker: some "wrong" sentences may still be acceptable.
"""
import random, re, unicodedata
import pandas as pd
from datasets import load_dataset


def load(cfg):
    parts = []
    for split in ("dev", "devtest"):
        ds = load_dataset("openlanguagedata/flores_plus", cfg, split=split).to_pandas()
        ds["key"] = split + "_" + (ds["id"].astype(str) if "id" in ds else ds.index.astype(str))
        parts.append(ds[["key", "text"]])
    return pd.concat(parts, ignore_index=True)


def swap_word(table):
    pattern = re.compile(r"(?<![\w'-])(" + "|".join(sorted(table, key=len, reverse=True)) + r")(?![\w'-])", re.I)

    def rule(s):
        m = pattern.search(s)
        if not m:
            return None
        new = table[m.group(1).lower()]
        if m.group(1)[0].isupper():
            new = new[0].upper() + new[1:]
        return s[:m.start()] + new + s[m.end():]

    return rule


def enclisis(s):
    for m in re.finditer(r"(?<![\w'-])(\w*[áéíóú]\w*[ae])se(?![\w'-])", s):
        word = m.group(0).lower()
        if len(m.group(1)) < 3 or word.endswith(("tese", "fase", "cese", "rase")):
            continue                                       # nouns such as hipótese, énfase, diócese
        stem = m.group(1).translate(str.maketrans("áéíóúÁÉÍÓÚ", "aeiouAEIOU"))
        new = f"Se {stem[0].lower() + stem[1:]}" if m.group(1)[0].isupper() else f"se {stem}"
        return s[:m.start()] + new + s[m.end():]
    return None


def drop_te(s):
    m = re.search(r"\b([Oo]m\b[^.,;:!?]{0,60}?)\bte\s+", s)
    return None if not m else s[:m.start()] + m.group(1) + s[m.end():]


def verb_second(s):
    m = re.match(r"^((?:Gister|Vandag|Daarna|Nou|Soms|Tans|Daar|In|Op|Na|Volgens|Sedert|Teen)\b[^,.;:]{0,40}?)"
                 r"\s(het|is|was|kan|sal|word|wil|moet|kon|sou)\s(hy|sy|hulle|ons|ek|jy|dit)\b", s)
    if not m:
        return None
    return f"{m.group(1)} {m.group(3)} {m.group(2)}" + s[m.end():]


def drop_final_nie(s):
    if len(re.findall(r"\bnie\b", s)) < 2:
        return None
    new = re.sub(r"\s+nie(?=[\"”']?[.!?][\"”']?\s*$)", "", s)
    return new if new != s else None


RULES = [
    ("gl", "es", "shared", "determiner gender", swap_word({"unha": "un", "un": "unha", "os": "as", "as": "os"})),
    ("gl", "es", "shared", "verb number", swap_word({"son": "é", "están": "está", "eran": "era", "foron": "foi"})),
    ("gl", "es", "different", "preposition contraction", swap_word(
        {"no": "en o", "na": "en a", "co": "con o", "coa": "con a", "polo": "por o", "pola": "por a",
         "do": "de o", "da": "de a", "nun": "en un", "nunha": "en unha"})),
    ("gl", "es", "different", "pronoun after verb", enclisis),
    ("af", "nl", "shared", "om te infinitive", drop_te),
    ("af", "nl", "shared", "verb second", verb_second),
    ("af", "nl", "different", "double negation", drop_final_nie),
]
english = load("eng_Latn").set_index("key")["text"]
data = {"gl": load("glg_Latn"), "af": load("afr_Latn")}
rng = random.Random(42)
rows = []
for lang, rel, typ, name, rule in RULES:
    found = []
    for key, text in zip(data[lang]["key"], data[lang]["text"]):
        text = unicodedata.normalize("NFC", text.strip())
        wrong = rule(text)
        if wrong and wrong != text and key in english.index:
            found.append((key, english[key], text, wrong))
    rng.shuffle(found)
    print(f"{lang} {typ:9s} {name:24s} {len(found)} sentences, using {min(len(found), 200)}")
    for key, en, good, bad in found[:200]:
        rows.append(dict(id=f"{lang}_{name.replace(' ', '_')}_{key}", lang=lang, relative=rel, type=typ, pattern=name,
                         english=en, correct=good, wrong=bad))
out = pd.DataFrame(rows)
out.to_csv("grammar_pairs/flores_pairs.tsv", sep="\t", index=False)
print("\nSAMPLE (changed part, 3 per pattern)")
for name, g in out.groupby("pattern", sort=False):
    for _, r in g.head(3).iterrows():
        a, b = r["correct"].split(), r["wrong"].split()
        i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"  {name:24s} …{' '.join(a[max(0, i - 3):i + 3])}  ->  …{' '.join(b[max(0, i - 3):i + 3])}")
print("TOTAL", len(out))
