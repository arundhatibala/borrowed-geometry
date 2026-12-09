#!/usr/bin/env python3
"""Rescore ablation outputs with COMET-Kiwi and sentence-level language ID.

File naming: {source}_ablate_{axis}_{none|probe_gap}_*.csv
`source` is the generation language, `axis` is the ablated direction.

If fastText fails in predict() with "Unable to avoid copy", you have NumPy 2:
run this in an environment with numpy<2.
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import fasttext
from huggingface_hub import hf_hub_download
from comet import download_model, load_from_checkpoint

OUTPUT_DIR = "speedy-llama/flat"
# New names, so earlier plots and the earlier summary are not overwritten.
PLOT_DIR = "speedy-llama/plots_lid"
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "ablation_summary_lid.csv")
os.makedirs(PLOT_DIR, exist_ok=True)

PAIRS = [
    ("es", "ca", "Spanish → Catalan"),
    ("ca", "es", "Catalan → Spanish"),
    ("es", "gl", "Spanish → Galician"),
    ("gl", "es", "Galician → Spanish"),
    ("ca", "gl", "Catalan → Galician"),
    ("gl", "ca", "Galician → Catalan"),
    ("de", "af", "German → Afrikaans"),
    ("af", "de", "Afrikaans → German"),
    ("de", "nl", "German → Dutch"),
    ("nl", "de", "Dutch → German"),
    ("nl", "af", "Dutch → Afrikaans"),
    ("af", "nl", "Afrikaans → Dutch"),
]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

CODES = {"es": "spa_Latn", "ca": "cat_Latn", "gl": "glg_Latn",
         "de": "deu_Latn", "nl": "nld_Latn", "af": "afr_Latn", "en": "eng_Latn"}

print("Loading COMET-Kiwi model...")
comet_path = download_model("Unbabel/wmt22-cometkiwi-da")
comet_model = load_from_checkpoint(comet_path)
print("COMET model loaded.")

print("Loading language ID model...")
lid_model = fasttext.load_model(
    hf_hub_download("facebook/fasttext-language-identification", "model.bin"))
print("Language ID model loaded.\n")


def raw_files(pattern):
    """Matching generation files, excluding the *_scored.csv files written here."""
    return sorted(
        f for f in glob.glob(os.path.join(OUTPUT_DIR, pattern))
        if not f.endswith("_scored.csv")
    )


def detect(series):
    """Predicted language code per output; 'empty' for blank outputs."""
    texts = [" ".join(str(t).split()) for t in series.fillna("")]
    if not texts:
        return []
    labels, _ = lid_model.predict(texts)
    return [lab[0].replace("__label__", "") if text else "empty"
            for text, lab in zip(texts, labels)]


def lid_shares(preds, source, axis, suffix=""):
    """Fraction of outputs in each language of interest."""
    target = float((preds == CODES[source]).mean())
    ablated = float((preds == CODES[axis]).mean())
    english = float((preds == CODES["en"]).mean())
    empty = float((preds == "empty").mean())
    return {
        f"lid_target{suffix}": target,
        f"lid_axis{suffix}": ablated,
        f"lid_english{suffix}": english,
        f"lid_empty{suffix}": empty,
        f"lid_other{suffix}": max(0.0, 1.0 - target - ablated - english - empty),
    }


def add_sentence_key(df):
    df = df.copy()
    if "row_id" in df.columns:
        df["_sentence_key"] = df["row_id"].astype(str)
    else:
        df["_sentence_key"] = df["source"].astype(str)
    return df


def score_file(fpath):
    scored_path = fpath.replace(".csv", "_scored.csv")
    if os.path.exists(scored_path):
        print(f"  Loading existing score: {scored_path}")
        df = pd.read_csv(scored_path)
        if "ablation_comet" in df.columns:
            df["comet_score"] = df["ablation_comet"]
        elif "comet_score" not in df.columns:
            raise ValueError(f"Could not find COMET score column in {scored_path}")
        return df

    df = pd.read_csv(fpath)
    required = ["source", "generated", "reference"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"{fpath} is missing required column: {col}")

    data = [
        {"src": str(row["source"]), "mt": str(row["generated"]), "ref": str(row["reference"])}
        for _, row in df.iterrows()
    ]
    print(f"  Scoring {len(data)} translations...")
    scores = comet_model.predict(data, batch_size=8, gpus=1)
    df["comet_score"] = scores.scores
    df["ablation_comet"] = df["comet_score"]
    df.to_csv(scored_path, index=False)
    print(f"  Saved: {scored_path}")
    return df


summary = []

for source, axis, pair_title in PAIRS:
    print("=" * 70)
    print(f"PAIR: {pair_title}")
    print("=" * 70)

    none_files = raw_files(f"{source}_ablate_{axis}_none_*.csv")
    if not none_files:
        print(f"WARNING: No none baseline found for {source} -> {axis}")
        continue

    none_file = max(none_files, key=os.path.getmtime)
    print(f"None baseline: {os.path.basename(none_file)}")

    none_df = add_sentence_key(score_file(none_file))
    if "group" not in none_df.columns:
        raise ValueError(f"{none_file} does not contain a 'group' column.")

    none_df["lid"] = detect(none_df["generated"])
    none_lookup = none_df[["_sentence_key", "comet_score", "lid", "generated"]].copy()
    if none_lookup["_sentence_key"].duplicated().any():
        raise ValueError(f"Duplicate sentence keys in none file: {none_file}")

    ablation_files = raw_files(f"{source}_ablate_{axis}_probe_gap_*.csv")
    if not ablation_files:
        print(f"No probe_gap files found for {source} -> {axis}")
        continue

    for fpath in ablation_files:
        filename = os.path.basename(fpath)
        print(f"\nProcessing: {filename}")

        df = add_sentence_key(score_file(fpath))
        for col in ["group", "alpha", "condition"]:
            if col not in df.columns:
                raise ValueError(f"{filename} is missing required column: {col}")

        df["lid"] = detect(df["generated"])

        # ONLY GOOD TRANSLATIONS
        good = df[df["group"] == 1].copy()
        print(f"Good translations: {len(good)}/{len(df)}")
        if good.empty:
            continue

        # Drop duplicate sentence keys for this test run
        before = len(good)
        good = good.drop_duplicates(subset="_sentence_key", keep="first").copy()
        after = len(good)

        if before != after:
            print(
                f"  Dropped {before - after} duplicate sentence(s); "
                f"using {after} unique sentences."
            )

        merged = good.merge(
            none_lookup,
            on="_sentence_key",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_none"),
        )

        if len(merged) != len(good):
            print(f"WARNING: only matched {len(merged)}/{len(good)} good sentences with none.")

        if merged.empty:
            print("ERROR: no good sentences matched. Skipping.")
            continue

        alpha = float(merged["alpha"].iloc[0])
        condition = str(merged["condition"].iloc[0])

        mean_none = float(merged["comet_score_none"].mean())
        mean_ablated = float(merged["comet_score"].mean())
        delta = (merged["comet_score"] - merged["comet_score_none"]).to_numpy()
        mean_delta = float(np.mean(delta))
        std_delta = float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0
        se_delta = std_delta / np.sqrt(len(delta))

        # Sentences classified as the target language both before and after ablation.
        stay = (
            (merged["lid_none"] == CODES[source]) & (merged["lid"] == CODES[source])
        ).to_numpy()
        merged.loc[merged["lid_none"] != CODES[source],
                   ["_sentence_key", "source", "generated_none", "lid_none"]].head(30).to_csv(
            os.path.join(PLOT_DIR, f"baseline_offtarget_{source}_{axis}.csv"),
            index=False)

        summary.append({
            "n_stay": int(stay.sum()),
            "delta_stay": float(delta[stay].mean()) if stay.any() else np.nan,
            "delta_rest": float(delta[~stay].mean()) if (~stay).any() else np.nan,
            "source": source,
            "axis": axis,
            "pair": f"{source} → {axis}",
            "pair_title": pair_title,
            "condition": condition,
            "alpha": alpha,
            "group": "good",
            "n": len(merged),
            "none_comet": mean_none,
            "ablation_comet": mean_ablated,
            "delta_none_relative": mean_delta,
            "se_delta": se_delta,
            **lid_shares(merged["lid"], source, axis),
            **lid_shares(merged["lid_none"], source, axis, "_none"),
            "source_file": filename,
        })

        # Sentences that were in the target language before ablation but not after,
        # saved for manual checking.
        switched = merged[
            (merged["lid_none"] == CODES[source]) & (merged["lid"] != CODES[source])
        ]
        switched_name = f"switched_{filename}"
        switched[[
            "_sentence_key", "source", "generated_none", "generated", "lid",
            "comet_score_none", "comet_score",
        ]].to_csv(os.path.join(PLOT_DIR, switched_name), index=False)

# Add alpha=0 using the same good-sentence pool represented by the ablation files.
summary_df = pd.DataFrame(summary)
if summary_df.empty:
    raise RuntimeError("No results were produced. Check that none and probe_gap files exist.")

baseline_rows = []

for source, axis, pair_title in PAIRS:
    pair_rows = summary_df[
        (summary_df["source"] == source) & (summary_df["axis"] == axis)
    ]
    if pair_rows.empty:
        continue

    none_files = raw_files(f"{source}_ablate_{axis}_none_*.csv")
    ablation_files = raw_files(f"{source}_ablate_{axis}_probe_gap_*.csv")
    if not none_files or not ablation_files:
        continue

    none_file = max(none_files, key=os.path.getmtime)
    none_df = add_sentence_key(score_file(none_file))

    good_keys = set()
    for fpath in ablation_files:
        abl = add_sentence_key(pd.read_csv(fpath))
        if "group" in abl.columns:
            good_keys.update(abl.loc[abl["group"] == 1, "_sentence_key"].astype(str))

    baseline_good = none_df[
        none_df["_sentence_key"].astype(str).isin(good_keys)
    ].copy()

    if baseline_good.empty:
        continue

    base_lid = pd.Series(detect(baseline_good["generated"]))

    baseline_rows.append({
        "source": source,
        "axis": axis,
        "pair": f"{source} → {axis}",
        "pair_title": pair_title,
        "condition": "none",
        "alpha": 0.0,
        "group": "good",
        "n": len(baseline_good),
        "none_comet": float(baseline_good["comet_score"].mean()),
        "ablation_comet": float(baseline_good["comet_score"].mean()),
        "delta_none_relative": 0.0,
        "se_delta": 0.0,
        **lid_shares(base_lid, source, axis),
        **lid_shares(base_lid, source, axis, "_none"),
        "source_file": os.path.basename(none_file),
    })

if baseline_rows:
    summary_df = pd.concat([summary_df, pd.DataFrame(baseline_rows)], ignore_index=True)

summary_df = summary_df.sort_values(["source", "axis", "alpha"])
summary_df.to_csv(SUMMARY_CSV, index=False)
print(f"\nSaved summary → {SUMMARY_CSV}")

# ============================================================
# One combined graph per measure: COMET score and LID shares
# ============================================================

COMBINED = [
    ("ablation_comet", "Mean COMET-Kiwi score",
     "dose_response_all_12_directions.png"),
    ("lid_target", "Share of outputs in the target language",
     "lid_target_all_12_directions.png"),
    ("lid_axis", "Share of outputs in the ablated language",
     "lid_axis_all_12_directions.png"),
    ("lid_english", "Share of outputs in English",
     "lid_english_all_12_directions.png"),
]

for column, ylabel, out_name in COMBINED:
    fig, ax = plt.subplots(figsize=(16, 10))

    for source, axis, pair_title in PAIRS:
        grp = summary_df[
            (summary_df["source"] == source) & (summary_df["axis"] == axis)
        ].sort_values("alpha")

        if grp.empty:
            continue

        ax.plot(
            grp["alpha"].to_numpy(),
            grp[column].to_numpy(),
            marker="o",
            linewidth=2,
            markersize=5,
            label=pair_title,
        )

    ax.set_xlabel("Ablation strength α", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(
        f"{ylabel} under language-direction ablation\n"
        "Good translations only (legend: generated → ablated)",
        fontsize=16,
    )
    ax.set_xlim(0.0, 0.5)
    ax.set_xticks(ALPHAS)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=10, ncol=2)

    plt.tight_layout()
    save_path = os.path.join(PLOT_DIR, out_name)
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")

# ============================================================
# Per-direction good-only graphs
# ============================================================

for source, axis, pair_title in PAIRS:
    grp = summary_df[
        (summary_df["source"] == source) & (summary_df["axis"] == axis)
    ].sort_values("alpha")

    if grp.empty:
        continue

    fig, (ax_comet, ax_lid) = plt.subplots(1, 2, figsize=(14, 6))

    ax_comet.plot(
        grp["alpha"].to_numpy(),
        grp["ablation_comet"].to_numpy(),
        marker="o",
        linewidth=2,
        markersize=6,
    )
    ax_comet.set_ylabel("Mean COMET-Kiwi score", fontsize=12)

    for column, label in [
        ("lid_target", "Target"),
        ("lid_axis", "Ablated language"),
        ("lid_english", "English"),
        ("lid_other", "Other"),
        ("lid_empty", "Empty"),
    ]:
        ax_lid.plot(
            grp["alpha"].to_numpy(),
            grp[column].to_numpy(),
            marker="o",
            linewidth=2,
            label=label,
        )
    ax_lid.set_ylabel("Share of outputs", fontsize=12)
    ax_lid.set_ylim(-0.02, 1.02)
    ax_lid.legend(fontsize=10)

    for ax in (ax_comet, ax_lid):
        ax.set_xlabel("Ablation strength α", fontsize=12)
        ax.set_xlim(0.0, 0.5)
        ax.set_xticks(ALPHAS)
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        f"Generate {source}, ablate {axis} (good translations only)", fontsize=14
    )
    plt.tight_layout()

    save_path = os.path.join(PLOT_DIR, f"dose_response_good_{source}_{axis}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")

print("\n" + "=" * 70)
print("LANGUAGE ID AT THE STRONGEST ALPHA (baseline → ablated)")
print("=" * 70)
for _, pair_rows in summary_df.groupby(["source", "axis"], sort=False):
    row = pair_rows.sort_values("alpha").iloc[-1]
    print(
        f"{row['pair']} (alpha={row['alpha']}): "
        f"target {row['lid_target_none']:.3f} → {row['lid_target']:.3f}, "
        f"ablated {row['lid_axis_none']:.3f} → {row['lid_axis']:.3f}, "
        f"English {row['lid_english_none']:.3f} → {row['lid_english']:.3f}"
    )

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
print(f"Summary: {SUMMARY_CSV}")
print(f"Plots and switched sentences: {PLOT_DIR}")
