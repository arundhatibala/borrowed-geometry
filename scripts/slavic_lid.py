#!/usr/bin/env python3
"""Language ID of the Slavic baseline translations. Run WITHOUT HF_HOME (fastText model in the default cache).
Reports, per model and language, the share labelled ru, uk, be, English, other: Belarusian mislabelled as
Russian or Ukrainian is the main thing to look for."""
import collections, csv, glob, os, re, sys
import pandas as pd
sys.path.insert(0, ".")
import lid_check as L
OUT = os.environ.get("CHECK_OUT", "slavic_lid.csv")
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
model = L.load_model()
CODE = {"ru": "rus_Cyrl", "uk": "ukr_Cyrl", "be": "bel_Cyrl", "en": "eng_Latn", "es": "spa_Latn", "ca": "cat_Latn",
        "gl": "glg_Latn", "de": "deu_Latn", "nl": "nld_Latn", "af": "afr_Latn"}
rows = []
for path in sorted(glob.glob(os.environ.get("CHECK_DIR", "slavic_baseline") + "/*/*.csv")):
    m, lang = path.split("/")[1], os.path.basename(path).split("_")[0]
    df = pd.read_csv(path)
    labels = []
    for text in df["generated"].fillna("").astype(str):
        t = " ".join(text.split())
        labels.append(model.predict(t, k=1)[0][0].replace("__label__", "") if t else "empty")
    c = collections.Counter(labels)
    n = len(labels)
    rows.append(dict(model=m, lang=lang, n=n, target=round(c[CODE[lang]] / n, 3),
                     russian=round(c["rus_Cyrl"] / n, 3), ukrainian=round(c["ukr_Cyrl"] / n, 3),
                     belarusian=round(c["bel_Cyrl"] / n, 3), english=round(c["eng_Latn"] / n, 3),
                     empty=round(c["empty"] / n, 3)))
pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).to_string())
