#!/usr/bin/env python3
"""English-to-X generation with or without language-direction ablation.

Based on ablation_batched.py. The ablation hook is unchanged: it removes
alpha * (h . v) v from the last-token hidden state at the chosen blocks, using
direction index block+1.

Changes from ablation_batched.py:
  - applies the model's chat template and asks for one sentence
  - evaluation sentences are a fixed pseudo-random set, the same for every
    language and model, with no filtering on COMET-Kiwi
  - accepts a `sentence` or `source` input column
  - loads direction vectors only when ablating, and requires the path
  - restricts sentences to a split file, so reference, layer-selection and
    evaluation sentences cannot mix (see make_split.py)
  - never overwrites an output file

Conditions: none (no hooks) or probe_gap (ablate at --layers).
--dry_run prints the selected count and one rendered prompt without loading
the model.
"""
import argparse
import datetime
import hashlib
import os

# Must be set before transformers is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", os.path.join(
    os.environ.get("SCRATCH", os.path.expanduser("~")), "hf_cache"))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LANG_NAMES = {"gl": "Galician", "es": "Spanish", "ca": "Catalan",
              "af": "Afrikaans", "nl": "Dutch", "de": "German",
              "ru": "Russian", "uk": "Ukrainian", "be": "Belarusian"}
MAX_INPUT_TOKENS = 1024
# Chat templates may print today's date; pin it so prompts match across runs.
PROMPT_DATE = datetime.datetime(2024, 7, 26)

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", required=True)
parser.add_argument("--revision", default=None, help="model snapshot hash")
parser.add_argument("--source_lang", required=True, choices=LANG_NAMES,
                    help="language to GENERATE (name kept from the old script)")
parser.add_argument("--axis_lang", required=True, choices=LANG_NAMES,
                    help="language whose direction is ablated")
parser.add_argument("--condition", required=True, choices=["none", "probe_gap", "random_matched", "other_matched", "part_shared", "part_specific"])
parser.add_argument("--other_lang", choices=LANG_NAMES,
                    help="other_matched only: the language whose direction receives the removed amount")
parser.add_argument("--axis_mode", choices=["full", "unique", "target", "common"], default="full",
                    help="probe_gap only. full: remove the axis language's direction (default). "
                         "unique: remove only the part of it orthogonal to the generated "
                         "language's direction. target: remove the generated language's own direction.")
parser.add_argument("--control_draw", type=int, default=0,
                    help="random_matched only: which random direction set (0, 1, ...)")
parser.add_argument("--layers", nargs="+", type=int, help="block indices")
parser.add_argument("--alpha", type=float, default=0.0)
parser.add_argument("--proj_threshold", type=float, default=0.0)
parser.add_argument("--input_csv", required=True)
parser.add_argument("--sentence_list", required=True,
                    help="splits/evaluation.csv or splits/layer_selection.csv; "
                         "only these sentences are used")
parser.add_argument("--vecs_npz", help="direction vectors; required for probe_gap")
parser.add_argument("--n", type=int, default=50)
parser.add_argument("--skip", type=int, default=0,
                    help="skip this many sentences of the fixed order")
parser.add_argument("--output_dir", required=True)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--dry_run", action="store_true")
args = parser.parse_args()

if (args.condition == "other_matched") != bool(args.other_lang) or args.other_lang in (args.axis_lang, args.source_lang):
    parser.error("--other_lang goes with other_matched only, and must differ from the source and axis languages")
if args.condition in ("probe_gap", "random_matched", "other_matched", "part_shared", "part_specific"):
    if not args.layers or not args.vecs_npz or not 0 < args.alpha <= 1:
        parser.error("every ablation condition needs --layers, --vecs_npz and 0 < --alpha <= 1")
    ablation_layers = sorted(set(args.layers))
else:
    if args.alpha != 0 or args.layers:
        parser.error("condition none takes no --layers and alpha 0")
    ablation_layers = []

layers_str = "_".join(map(str, ablation_layers)) or "none"
out_file = os.path.join(
    args.output_dir,
    f"{args.source_lang}_ablate_{args.axis_lang}_{args.condition}"
    f"{args.control_draw if args.condition == 'random_matched' else ''}"
    f"{args.other_lang if args.condition == 'other_matched' else ''}"
    f"{'' if args.axis_mode == 'full' else '_mode' + args.axis_mode}"
    f"_L{layers_str}_a{args.alpha}_t{args.proj_threshold}.csv")
if os.path.exists(out_file) and not args.dry_run:
    raise SystemExit(f"{out_file} exists; choose a new --output_dir")

torch.manual_seed(args.seed)
np.random.seed(args.seed)


# ---------------------------------------------------------------- sentences
def fixed_order_key(sentence):
    """Depends only on the sentence and seed, not on file, language or model."""
    return hashlib.sha256(f"{args.seed}\x00{sentence.strip()}".encode()).hexdigest()


df = pd.read_csv(args.input_csv)
source_col = next((c for c in ("sentence", "source") if c in df.columns), None)
if source_col is None:
    raise SystemExit(f"{args.input_csv} needs a 'sentence' or 'source' column")
# Some files hold malformed extra rows without a sentence.
df = df[df[source_col].notna()].copy()
df["_sentence"] = df[source_col].astype(str).str.strip()
df = df[df["_sentence"] != ""].drop_duplicates("_sentence")
allowed = set(pd.read_csv(args.sentence_list)["sentence"].astype(str).str.strip())
missing = allowed - set(df["_sentence"])
if missing:
    raise SystemExit(f"{len(missing)} listed sentences are not in {args.input_csv}")
df = df[df["_sentence"].isin(allowed)].copy()
df["_key"] = df["_sentence"].map(fixed_order_key)
sample = df.sort_values("_key").iloc[args.skip:args.skip + args.n].reset_index(drop=True)
if len(sample) < args.n:
    raise SystemExit(f"Only {len(sample)} sentences available, {args.n} requested")
set_hash = hashlib.sha256("".join(sample["_key"]).encode()).hexdigest()[:12]
print(f"Sentences: {len(sample)} (skip {args.skip}) | set id {set_hash}")


# ---------------------------------------------------------------- prompts
def make_prompt(source, language):
    return (f"Translate the following sentence from English to {language}.\n"
            "Output only the translation, with no explanations or extra text.\n\n"
            f"{source}")


tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def render(source):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": make_prompt(source, LANG_NAMES[args.source_lang])}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,       # used by Qwen3; other templates ignore it
        date_string=PROMPT_DATE.strftime("%d %b %Y"),   # Llama header
        strftime_now=PROMPT_DATE.strftime,              # Apertus header
    )


example = render(sample["_sentence"][0])
print("----- rendered prompt (first sentence) -----")
print(example)
print("----- end of prompt -----")
if args.dry_run:
    raise SystemExit(0)


# ---------------------------------------------------------------- model
model = AutoModelForCausalLM.from_pretrained(
    args.model, revision=args.revision, dtype=torch.bfloat16, device_map="auto",
    attn_implementation="sdpa", low_cpu_mem_usage=True).eval()
device = next(model.parameters()).device
TEXT_CONFIG = model.config.get_text_config()   # Gemma 3 keeps the text settings in a sub-config
n_layers = TEXT_CONFIG.num_hidden_layers


def decoder_layers(m):
    """The decoder blocks: model.model.layers (Llama, Apertus, Qwen) or the language model's (Gemma 3)."""
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers"):
        obj = m
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise SystemExit("Could not find the decoder layers")


LAYERS = decoder_layers(model)
if len(LAYERS) != n_layers:
    raise SystemExit(f"Found {len(LAYERS)} blocks, config says {n_layers}")
print(f"Model loaded | {n_layers} layers | {device}")


# ---------------------------------------------------------------- hooks
def random_direction(vector, layer):
    """Seeded unit vector orthogonal to the language direction (norm-matched control)."""
    gen = torch.Generator().manual_seed(
        int(hashlib.sha256(f"{args.seed}|{args.control_draw}|{args.axis_lang}|{layer}"
                           .encode()).hexdigest()[:8], 16))
    r = torch.randn(vector.shape[0], generator=gen)
    v = vector / (vector.norm() + 1e-8)
    r = r - (r @ v) * v
    return r / (r.norm() + 1e-8)


LOG = {"pre": {}, "dec_sum": {}, "dec_n": {}}   # per batch, per block
DECODE_STEPS = 8   # decode steps counted; later steps may be padding after EOS


def other_direction(other_vector, vector):
    """Another language's direction with its component along `vector` removed, unit length.
    Used like random_direction: the same amount alpha*(h.v) is subtracted along it."""
    v = vector / (vector.norm() + 1e-8)
    u = other_vector - torch.dot(other_vector, v) * v
    return u / (u.norm() + 1e-8)


def common_component(npz, axis_lang):
    """(layers, hidden): unit mean of the unit directions of the OTHER family's three languages."""
    others = ("de", "nl", "af") if axis_lang in ("es", "ca", "gl") else ("es", "ca", "gl")
    stack = [torch.tensor(npz[f"v_{o}"], dtype=torch.float32) for o in others]
    mean = sum(x / (x.norm(dim=1, keepdim=True) + 1e-8) for x in stack) / len(stack)
    return mean / (mean.norm(dim=1, keepdim=True) + 1e-8)


def make_ablation_hook(vector, alpha, control=None, layer=None):
    """control: None removes alpha*(h.v)v. Otherwise subtracts the SAME amount
    alpha*(h.v), but along the unit vector `control` (same size, random direction)."""
    def hook(module, inputs, output):
        hidden, rest = (output, None) if isinstance(output, torch.Tensor) \
            else (output[0], output[1:])
        if hidden.ndim != 3 or hidden.shape[1] == 0:
            return output
        last = hidden[:, -1, :].float()
        v = vector.to(device=last.device, dtype=last.dtype)
        v = v / (v.norm() + 1e-8)
        proj = last @ v
        share = proj.abs() / (last.norm(dim=-1) + 1e-8)   # removed share of the state, per sentence
        if hidden.shape[1] > 1:                            # prompt pass: last prompt token
            LOG["pre"][layer] = torch.stack([proj.abs(), share]).cpu()
        elif LOG["dec_n"].get(layer, 0) < DECODE_STEPS:    # first generated tokens
            LOG["dec_sum"][layer] = LOG["dec_sum"].get(layer, 0) + torch.stack([proj.abs(), share]).cpu()
            LOG["dec_n"][layer] = LOG["dec_n"].get(layer, 0) + 1
        if args.proj_threshold > 0:
            gate = (proj.abs() > args.proj_threshold).to(last.dtype)
        else:
            gate = torch.ones_like(proj)
        if control is None:
            last = last - alpha * gate.unsqueeze(-1) * proj.unsqueeze(-1) * v
        else:
            r = control.to(device=last.device, dtype=last.dtype)
            last = last - alpha * gate.unsqueeze(-1) * proj.unsqueeze(-1) * r
        hidden[:, -1, :] = last.to(hidden.dtype)
        return hidden if rest is None else (hidden,) + rest

    return hook


handles = []
if ablation_layers:
    npz = np.load(args.vecs_npz)
    vectors = torch.tensor(npz[f"v_{args.axis_lang}"], dtype=torch.float32)
    if args.axis_mode != "full":
        if args.condition != "probe_gap":
            raise SystemExit("--axis_mode applies to probe_gap only")
        own = torch.tensor(npz[f"v_{args.source_lang}"], dtype=torch.float32)
        own = own / (own.norm(dim=1, keepdim=True) + 1e-8)
        if args.axis_mode == "target":
            vectors = own
        elif args.axis_mode == "common":
            vectors = common_component(npz, args.axis_lang)
        else:
            unit = vectors / (vectors.norm(dim=1, keepdim=True) + 1e-8)
            rest = unit - (unit * own).sum(dim=1, keepdim=True) * own
            vectors = rest / (rest.norm(dim=1, keepdim=True) + 1e-8)
    expected = (n_layers + 1, TEXT_CONFIG.hidden_size)
    if tuple(vectors.shape) != expected:
        raise SystemExit(f"Vectors have shape {tuple(vectors.shape)}, expected {expected}")
    for layer in ablation_layers:
        if not 0 <= layer < n_layers:
            raise SystemExit(f"Block {layer} is outside 0..{n_layers - 1}")
        if layer == n_layers - 1:
            print("NOTE: final block selected. Check that vector index "
                  f"{layer + 1} was estimated on the same state the hook changes "
                  "(before or after the final normalisation).")
        control = None
        if args.condition == "random_matched":
            control = random_direction(vectors[layer + 1], layer)
        elif args.condition == "other_matched":
            other = torch.tensor(npz[f"v_{args.other_lang}"][layer + 1], dtype=torch.float32)
            control = other_direction(other, vectors[layer + 1])
        elif args.condition in ("part_shared", "part_specific"):
            v = vectors[layer + 1] / (vectors[layer + 1].norm() + 1e-8)
            c = common_component(npz, args.axis_lang)[layer + 1]
            shared = torch.dot(v, c) * c          # NOT unit length: the two parts add up to v
            control = shared if args.condition == "part_shared" else v - shared
            print(f"  block {layer}: cos(direction, common) = {float(torch.dot(v, c)):.3f}")
        handles.append(LAYERS[layer].register_forward_hook(
            make_ablation_hook(vectors[layer + 1], args.alpha, control, layer)))
        print(f"Hook on block {layer}, vector index {layer + 1}"
              f"{' (random control, draw ' + str(args.control_draw) + ')' if args.condition == 'random_matched' else ''}")


# ---------------------------------------------------------------- generation
results = []
for start in range(0, len(sample), args.batch_size):
    batch = sample.iloc[start:start + args.batch_size]
    prompts = [render(s) for s in batch["_sentence"]]
    # The template already contains the special tokens.
    inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=False)
    if inputs["input_ids"].shape[1] > MAX_INPUT_TOKENS:
        raise SystemExit("A prompt is longer than the input limit")
    inputs = inputs.to(device)
    LOG["pre"].clear(); LOG["dec_sum"].clear(); LOG["dec_n"].clear()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                    use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id)
    new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    if ablation_layers:
        pre = torch.stack([LOG["pre"][l] for l in ablation_layers]).mean(dim=0)       # (2, B)
        dec = torch.stack([LOG["dec_sum"][l] / LOG["dec_n"][l] for l in ablation_layers]).mean(dim=0)
    else:
        pre = dec = torch.zeros(2, len(batch))
    for i, ((_, row), text) in enumerate(zip(batch.iterrows(), texts)):
        results.append({
            "removed_abs_prompt": float(pre[0, i]),    # |h.v| at the last prompt token, mean over blocks
            "removed_share_prompt": float(pre[1, i]),  # |h.v| / ||h||, same token
            "removed_abs_decode": float(dec[0, i]),    # same, first 8 generated tokens
            "removed_share_decode": float(dec[1, i]),
            "source": row["_sentence"],
            "reference": row.get("translation", ""),
            "generated": text.strip(),
            "group": 1,                       # kept for the downstream scripts
            "group_name": "selected",
            "baseline_comet": row.get("comet_kiwi", np.nan),
            "condition": args.condition,
            "source_lang": args.source_lang,
            "axis_lang": args.axis_lang,
            "alpha": args.alpha,
            "axis_mode": args.axis_mode,
            "other_lang": args.other_lang or "",
            "proj_threshold": args.proj_threshold,
            "ablation_layers": str(ablation_layers),
            "model": args.model,
            "revision": args.revision or "",
            "sentence_set": set_hash,
            "sentence_list": os.path.basename(args.sentence_list),
        })
    print(f"[{len(results)}/{len(sample)}]", flush=True)

for handle in handles:
    handle.remove()

os.makedirs(args.output_dir, exist_ok=True)
pd.DataFrame(results).to_csv(out_file, index=False)
print(f"Saved {len(results)} rows to {out_file}")
