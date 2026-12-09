#!/usr/bin/env python3
"""Does the transformers 'incorrect regex pattern' warning change COMET-Kiwi's tokenisation?

Tokenises real full-run outputs (all six target languages) and their English sources with the encoder tokenizer
as COMET loads it, and again with fix_mistral_regex=True, and counts differing token sequences.
Zero differences means the warning has no effect on any score. CPU only; run with HF_HOME on scratch, offline.
"""
import glob, sys
import pandas as pd
from transformers import AutoTokenizer

plain = AutoTokenizer.from_pretrained("microsoft/infoxlm-large")
try:
    fixed = AutoTokenizer.from_pretrained("microsoft/infoxlm-large", fix_mistral_regex=True)
except Exception as e:
    sys.exit(f"RESULT cannot load with fix_mistral_regex=True: {type(e).__name__}: {str(e)[:300]}")
print("tokenizer class:", type(plain).__name__, "| fixed:", type(fixed).__name__)
texts = []
for code in ("es", "ca", "gl", "de", "nl", "af"):
    for p in sorted(glob.glob(f"full_runs/llama/none/{code}_ablate_*.csv"))[:1] + \
             sorted(glob.glob(f"full_runs/llama/window/real/{code}_ablate_*_a1.0_*.csv"))[:1]:
        df = pd.read_csv(p)
        texts += df["generated"].fillna("").astype(str).tolist() + df["source"].astype(str).tolist()
a = plain(texts)["input_ids"]
b = fixed(texts)["input_ids"]
diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
print(f"RESULT {len(diff)} of {len(texts)} texts tokenise differently")
# Reference: the original SentencePiece tokenizer (slow class), which the checkpoint was trained with.
try:
    slow = AutoTokenizer.from_pretrained("microsoft/infoxlm-large", use_fast=False)
    c = slow(texts)["input_ids"]
    print(f"RESULT reference={type(slow).__name__}: ours differs on {sum(x != y for x, y in zip(a, c))}, "
          f"'fixed' differs on {sum(x != y for x, y in zip(b, c))} of {len(texts)} texts")
except Exception as e:
    print(f"RESULT reference tokenizer unavailable: {type(e).__name__}: {str(e)[:200]}")
for i in diff[:5]:
    print(" example:", repr(texts[i][:100]), "\n  plain", plain.convert_ids_to_tokens(a[i])[:20], "\n  fixed", fixed.convert_ids_to_tokens(b[i])[:20])
