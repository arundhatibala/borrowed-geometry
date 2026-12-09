# Borrowed Geometry: methodology

Last updated: 2026-12-01. Target: ACL 2027 via ACL Rolling Review, due 2027-01-04.

Status labels: **Done**, **Planned**, **Open** (needs a check or decision).

## 1. Question

Does removing one language's direction during English-to-X translation affect the
two orderings of a related language pair differently?

## 2. Setup

| Item | Value |
|---|---|
| Models | Llama-3.1-8B-Instruct, Apertus-8B-Instruct-2509, Qwen3-8B |
| Languages | es, ca, gl; de, nl, af |
| Pairs | es-ca, es-gl, ca-gl, de-nl, de-af, nl-af, both orderings |
| Source data | English side of CoVoST 2; 5,000 selected sentences |
| Quality metric | COMET-Kiwi (`wmt22-cometkiwi-da`) |
| Language ID | `facebook/fasttext-language-identification` |
| Cluster | Clariden, folder `thesis-final`, uenv `pytorch/v2.8.0:v1` |

Notation: `A→B` or `A_ablate_B` means generate language A while ablating the
direction of language B.

### Qwen3-8B

| Item | State |
|---|---|
| Saved translations | **Done**: 5,000 per language in `translations/qwen/`, same sentences as `data.csv` and the Llama files, with COMET-Kiwi scores |
| Language checks | **Done** (automatic) |
| Translation script | `translate-local.py` applies the chat template and puts 10 sentences in each prompt |
| Directions and projections | **Open**: `references-qwen/`, `probe-results-qwen/` and `figures-qwen/` exist, contents not verified |
| Layer selection, pilot, ablation | **Planned** |

The saved Qwen translations used 10 sentences per prompt; the ablation runs use
one. Do not use them as the α = 0 baseline.

## Progress by model

Updated 2026-12-01.

| Step | Llama | Apertus | Qwen |
|---|---|---|---|
| Weights on Clariden | Restored | Restored | Readable |
| Saved translations (5,000 per language) | Done | Done | Done |
| Language ID and LLM judge on them | Done | Done | Done |
| Reference directions (50, >= 0.85) | Existing (`references-llama/`) | **Rebuilt and verified** (`references-apertus-50/`) | Existing (`references-qwen/`) |
| Reference stability test | Done | Done | Done |
| `ablation_chat.py` prompt dry run | Done | Done | Done |
| Baseline pilot (50 sentences per language) | **Passed** 300/300 in target | **Passed** 300/300 | **Passed** 299/300 |
| Layer selection (held-out) | **Done**: window 27-30; common 26-29 | **Done**: window 27-30; common 30 | **Done**: both 31-34 |
| Full baseline and ablation | Not run | Not run | Not run |
| COMET-Kiwi, language checks, asymmetry on new runs | Not run | Not run | Not run |

### Baseline pilot results (job 4081995, 2026-12-01)

`ablation_chat.py`, no ablation, 18 files, the same 50 sentences everywhere (set
id `445dcce26f98`). 899 of 900 outputs identified as the target language. No
added notes, repetition, multiple lines or copied English by the automatic rules.
One flag: Qwen Galician, identified as Portuguese. Outputs in `pilot_chat/` on
Clariden. Translation quality not scored; reference sentences not excluded.

## 3. Pipeline

| Step | What | Script | Status |
|---|---|---|---|
| 0a | Language and output checks on saved translations | `scripts/lid_check.py` | **Done** (automatic checks); LLM judge done |
| 0b | Baseline pilot, 50 sentences per language and model, α = 0 | `ablation_chat.py` | **Done**, passed |
| 1 | Language directions | `extract_references.py` / `extract-ref.py` | **Open** |
| 2 | Layer selection on held-out sentences | `compute_projections.py`, `find_common_layers.py` | **Planned** |
| 3 | Ablation, both orderings, α = 0.1–0.5, plus α = 0 | `ablation_chat.py` | **Planned** |
| 4a | COMET-Kiwi scoring | `rescore-3.py` | **Planned**, paths need changing |
| 4b | Language and output checks on new outputs | `scripts/lid_check.py` | **Planned** |
| 5 | Asymmetry tests and plots | `lid_breakdown.py`, `plot-llama.py` | **Planned**, paths need changing |

### Reference-size test (job 4081854, done)

`scripts/reference_convergence.py`, all three models, sizes 25-200. Reference
sentences must be excluded from evaluation; `ablation_chat.py` does not do this
yet.

### Reference directions (decided 2026-12-01)

Rule: 50 translations per language sampled at random (seed 42) from those with
COMET-Kiwi >= 0.85; English from the source sentences of the Spanish sample;
neutral continuation prompt per language, no chat template.

| Model | Folder | State |
|---|---|---|
| Llama | `references-llama/` | Existing, settings record 50 and 0.85 |
| Qwen | `references-qwen/` | Existing, settings record 50 and 0.85 |
| Apertus | `references-apertus-50/` | Rebuilt (job 4081919), verified: 50 sentences per language, 0.85, vectors (33, 4096); revision `b946d404`; sampled sentences saved |

Stability, lowest late-layer cosine between disjoint sets (top-400 pool, so
approximate for this rule). Report this.

| Model | 50 sentences | 200 sentences |
|---|---|---|
| Llama | 0.977-0.989 | 0.993-0.997 |
| Apertus | 0.969-0.993 | 0.992-0.998 |
| Qwen | 0.965-0.990 | 0.991-0.997 |

### Sentence split (`scripts/make_split.py`)

- reference: union of all sentences behind any model's directions.
- layer_selection: next 500 in the seeded hash order.
- evaluation: all remaining shared sentences.
- Llama and Qwen reference sentences were redrawn and match the saved
  references (lowest-layer cosine 1.000000, job 4082304).
- Created 2026-12-01: reference 815 (id `9b01c004c5d0`), layer selection 500
  (`ae0d08f88be4`), evaluation 3,685 (`bfd11a24143e`). No overlap.
- `ablation_chat.py` now requires `--sentence_list`.

### Layer selection: exact method and reasons (fixed 2026-12-01)

Script: `scripts/layer_selection.py`. Job 4082361 (account a0272), one task per
model. Rule fixed before any result from this run.

#### Inputs

| Input | Llama | Apertus | Qwen |
|---|---|---|---|
| Model revision | `0e9e39f2` | `b946d404` | cached default (not pinned) |
| Directions | `references-llama` | `references-apertus-50` | `references-qwen` |
| Translations | `translations/llama` | `translations/apertus` | `translations/qwen` |
| Transformer blocks | 32 | 32 | 36 |
| Candidate hidden-state indices | 16-31 | 16-31 | 18-35 |

Sentences: the 500 in `splits/layer_selection.csv` (id `ae0d08f88be4`).

#### Steps

1. Source languages: Galician (Romance) and Afrikaans (West Germanic). Axis
   languages: es and ca for Galician; nl and de for Afrikaans.
2. Run each saved translation through the model as plain text (no prompt, no chat
   template, at most 256 tokens). Average each hidden state over all its tokens.
3. For every hidden-state index l: p(l) = mean over sentences of |h(l) . v(l)|,
   with v the unit-normalised direction of the axis language at index l.
4. Candidates: second half of the network, final index excluded.
5. Per pair, keep candidates with p(l) >= mean + 0.25 * sample std, both taken
   over that pair's candidates.
6. Family set: intersection of the two pairs' sets. If empty, use the es pair
   (Romance) or the nl pair (Germanic).
7. Ablate block l - 1 with the direction of index l.
8. **Changed 2026-12-02, after seeing the family results and before any ablation:**
   one set per model = intersection of the Romance and Germanic family sets,
   used for all pairs. File: `layer_selection_v2/model_common_blocks.json`.

#### Reasons

| Choice | Reason | Limit |
|---|---|---|
| Same rule for three models | Earlier runs differed (Apertus 0.25, Llama 0.5 on prompt hidden states), so models were not comparable | - |
| Held-out sentences | Keeps evaluation data out of selection | 500 is a chosen size |
| Gl and Af as sources | Lowest-resource language of each family; follows the thesis | Layers are not selected for the other pairs |
| Translation text | Matches the draft's description and the Apertus-side extraction script | Ablation acts on the last token during prompted generation, a different state |
| Mean absolute projection | Same quantity as the thesis and draft (equation 1) | Large projection does not show a layer matters for translation; magnitudes are not comparable across models |
| Second half | Prior work places language-specific processing late (Wendler et al. 2024; Tang et al. 2024); thesis used l >= 16 | Excludes earlier layers by assumption |
| 0.25 std | Continuity with the thesis | No theoretical basis; the choice follows results already seen |
| Intersection | One configuration per family, shared by both pairs | Can be empty, hence the fallback |
| Exclude final index | Hugging Face returns it after the final normalisation; a hook on the last block changes the state before it | Departs from the thesis and from the earlier Llama set |
| Block = index - 1 | Index 0 is the embedding output; block i produces index i + 1 | Differs from the draft, which describes ablating one position later |

#### Results (job 4082361, completed 2026-12-02)

Primary rule (sigma 0.25, final index excluded). Outputs:
`layer_selection_v2/<model>.json` and `<model>_projections.csv` on Clariden.

| Model | Family | Pair sets (hidden-state indices) | Used (indices) | Blocks to ablate |
|---|---|---|---|---|
| Llama | Romance | es 26-31; ca 25, 27-30 | 27-30 | 26, 27, 28, 29 |
| Llama | Germanic | nl 26-31; de 24, 26-30 | 26-30 | 25, 26, 27, 28, 29 |
| Apertus | Romance | es 28-31; ca 28-31 | 28-31 | 27, 28, 29, 30 |
| Apertus | Germanic | nl 28-31; de 31 | 31 | 30 |
| Qwen | Romance | es 29, 30, 32-35; ca 32-35 | 32-35 | 31, 32, 33, 34 |
| Qwen | Germanic | nl 32-35; de 31-35 | 32-35 | 31, 32, 33, 34 |

No family needed the fallback. Notes:
- The set size differs across models (one block for Apertus Germanic, five for
  Llama Germanic), so total ablation strength is not matched across models.
- With the final index included, Llama selects only index 32 in every family,
  consistent with its post-normalisation scale; excluding it was kept.
- sigma 0.5 gives the same or a subset of the sets (see the json files).
- These differ from earlier runs (Llama blocks 29-31; Apertus 25, 27 and
  27, 28, 31).

#### Final per model (decided 2026-12-02)

| Model | Romance indices | Germanic indices | Common indices | **Blocks to ablate** | Same at sigma 0.5 |
|---|---|---|---|---|---|
| Llama | 27-30 | 26-30 | 27-30 | **26, 27, 28, 29** | 26, 27, 28 |
| Apertus | 28-31 | 31 | 31 | **30** | Same |
| Qwen | 32-35 | 32-35 | 32-35 | **31, 32, 33, 34** | Same |

Reason: one configuration per model, applied to every pair, so differences
between pairs cannot come from different layers. The change was made after the
per-family results were known, so it is not a pre-specified rule; say so.
Apertus is left with a single block, so its ablation is weaker than Llama's or
Qwen's at the same alpha; the models' effect sizes are not comparable in size.

#### Two layer settings, both run (decided 2026-12-02, before any ablation)

| Setting | Rule | Llama blocks | Apertus blocks | Qwen blocks |
|---|---|---|---|---|
| **Primary: window** | 4 neighbouring indices with the highest mean of the four pair curves, each divided by its own maximum; final index excluded; block = index - 1 | 27, 28, 29, 30 | 27, 28, 29, 30 | 31, 32, 33, 34 |
| **Sensitivity: common** | Intersection of the Romance and Germanic family sets (sigma 0.25) | 26, 27, 28, 29 | 30 | 31, 32, 33, 34 |

Both are run for every model with identical sentences, alpha values and scoring.
Both are reported. Qwen's two settings are identical, so it needs one run.

- Neither setting is to be chosen on the size, significance or cleanness of the
  asymmetry. The primary is the window because it gives the models equal width.
- The window rule and its width of 4 were fixed after the selection results were
  known (a second rule change); say so in the paper.
- Equal width does not equalise ablation strength across models.
- Do not change either setting after seeing ablation results.
- Checks that may be used to judge a setting: outputs stay in the target
  language at the smallest alpha, and no collapse into unusable text.

#### Sensitivity (reported by the same job)

sigma 0.5 without the final index; sigma 0.25 and 0.5 with it. These are for
reporting, not for choosing the set after seeing ablation results.

#### Wording for the paper

Selection uses projections, so the selected layers' projections are not
independent evidence for the geometry claim.

#### Earlier selections (not used in the rerun)

| Model | Setting | Layers used |
|---|---|---|
| Apertus (thesis) | sigma 0.25 | 25, 27 (Romance); 27, 28, 31 (Germanic) |
| Apertus (file of 2026-09-10) | sigma 0.5 | No shared Romance layers |
| Llama (2026-09-18) | sigma 0.5, prompt hidden states | Blocks 29-31 ablated |

### Small ablated test (job 4088064, completed 2026-12-02)

50 layer-selection sentences; directions gl∖es, es∖gl, af∖nl, nl∖af; α 0.1 and 0.5; unablated baseline; window and common settings (Qwen window only). Checked with `scripts/ablation_test_check.py`. Purpose: hooks work, outputs stay readable, effect grows with α. Not used for any result.

| Model | Baseline in target | Changed vs baseline, α 0.1 → 0.5 | In target at α 0.5 |
|---|---|---|---|
| Llama | 50/50 per direction | 2–32 → 11–50 | 49–50 of 50 |
| Apertus | 50/50 per direction | 2–27 → 9–46 | 49–50 of 50 |
| Qwen3-8B | 50/50 per direction | 8–35 → 36–50 | af∖nl 34/50 (14 English), gl∖es 42/50 (5 English); others 50/50 |

- Hooks work: outputs change in every setting and more at α 0.5 than 0.1.
- Llama and Apertus stay readable at α 0.5. A few Galician outputs are labelled Portuguese by the fastText ID; the judge handles those.
- Qwen at α 0.5 on blocks 31–34 switches to English and adds notes in some directions. Qwen α for the full run is open and must be fixed before any COMET result exists (options: drop 0.5, or add 0.25).
- Slurm marked task 2 (Qwen) FAILED with exit code 1 although all 8 outputs were written. Cause: the script's last line was `[ -n "$COM" ] && run ...`, which returns 1 when Qwen has no common setting, and `set -e` exits with it. No generation failed. Fix for the full run: use `if` instead of `&&`.

### Dose and control tests (2026-12-02/03, 50 layer-selection sentences)

Same 50 sentences, window setting, all three models, four directions. Real ablation at α 0.1, 0.2, 0.25, 0.3, 0.4, 0.5 (also 0.75 and 1.0 for the real ablation and control, run first). Norm-matched random control: one random draw. COMET-Kiwi (`scripts/score_dose.py`, `scripts/score_control.py`) and language ID (`scripts/ablation_lid_summary.py`). Results in `lid_check_saved/test_{dose,control,lid}_summary.csv`. Diagnostic only, not results.

- Control: at each hooked block it subtracts α·(h·v) along a seeded random unit vector orthogonal to v. Per block the subtracted amount equals that of the real ablation for the same state, but the totals are not identical: the real ablation also lowers h·v in later blocks, so the control subtracts somewhat more in total (logged: 6.9 against 4.2 at α 0.4, Llama gl∖es, 16 sentences). This makes the control conservative.
- Up to α 0.5: Galician and Afrikaans lose COMET-Kiwi, Spanish and Dutch do not (Llama af −0.10, Qwen af −0.34, Qwen gl −0.11 at α 0.5). The control stays within about 0.03. Apertus barely moves up to α 0.5 (af −0.019).
- Language: control stays 50/50 in the target language everywhere. Real ablation: Llama and Apertus 48–50/50 up to α 0.5; Qwen af 34/50 and gl 42/50 at α 0.5, the rest English.
- α 0.75 and 1.0: lower-resource outputs switch to English (Llama af 25/50, Apertus af 36/50, Qwen af 5/50 in target at α 1.0), so COMET there mixes switching and quality loss. Report in-target share beside every COMET result and COMET on the stayed-in-target subset as a diagnostic.
- Mean COMET change is monotone in α for the lines that move (small ups at low α are inside the standard error). Per-sentence monotonicity not tested.
- Open threat: the asymmetry could come from the size removed (|h·v|), which differs by direction. Handled in the full run by logging the removed amount per sentence and comparing at equal removed amount.

### Full run (decided 2026-12-03, before any evaluation result)

- Sentences: first 2,000 of `splits/evaluation.csv` in the fixed hash order (set id 92139ebfe29e, identical for all models).
- α: 0 (baseline), 0.2, 0.4, 0.6, 0.8, 1.0.
- Conditions: real ablation and norm-matched random control with 3 draws (0, 1, 2).
- Layers: window for all models; common for Llama and Apertus (Qwen's common set equals its window).
- Directions: gl∖es, es∖gl, af∖nl, nl∖af.
- Logged per sentence: `removed_abs_prompt`, `removed_share_prompt` (|h·v| and |h·v|/‖h‖ at the last prompt token, mean over hooked blocks) and the same over the first 8 generated tokens. The amount removed is α times |h·v|.
- Script: `scripts/run_full.sh`, Slurm array 0–19 (model × setting × direction), batch 32. Tested on 16 sentences; not yet submitted.

### Full run: first results (scored 2026-12-04, job 4107104)

`score_full.py` (fastText language ID with the `lid_check.py` rules, then COMET-Kiwi) → `full_runs_scored/`; `summarise_full.py` → `full_runs_summary.csv` (one row per file; COMET change against the same model's baseline, paired by sentence; "stay" = sentences in the target language in both outputs). Random = mean of the three draws. The COMET tokenizer (`microsoft/infoxlm-large`) prints a warning about its regex. Checked 2026-12-07 (`check_comet_tokenizer.py`): on 48,000 texts the tokenisation used equals the original SentencePiece tokenizer exactly (0 differences), while the suggested `fix_mistral_regex=True` differs on 47,979. The warning is a false alarm; no score changes.

COMET change on stayed outputs, window setting, real (random) at α 0.6 / 1.0:

| Direction | Llama | Apertus | Qwen3-8B |
|---|---|---|---|
| gl∖es | −0.022 (−0.004) / −0.058 (−0.009) | −0.019 (−0.003) / −0.078 (−0.009) | −0.139 (−0.007) / −0.271 (−0.026) |
| es∖gl | −0.000 / −0.001 | −0.001 / −0.000 | −0.015 / −0.074 |
| af∖nl | −0.164 (−0.009) / −0.338 (−0.037) | −0.066 (−0.007) / −0.200 (−0.036) | −0.330 (−0.032) / −0.399 (−0.118) |
| nl∖af | −0.005 / −0.010 | −0.000 / −0.000 | −0.022 / −0.047 |
| gl∖ca | −0.002 / −0.004 | −0.001 / −0.002 | −0.003 / −0.008 |
| af∖de | −0.003 / −0.006 | −0.004 / −0.007 | −0.014 / −0.024 |
| ca∖es | −0.012 / −0.020 | −0.010 / −0.028 | −0.058 / −0.138 |
| ca∖gl | −0.004 / −0.006 | −0.001 / −0.002 | −0.031 / −0.085 |
| de∖nl, de∖af | ≈ 0 | ≈ 0 | ≈ 0 |

- Asymmetry holds in all three models: removing the high-resource relative hurts the low-resource language; the reverse does little (Qwen's es∖gl is the exception in size, still far smaller than gl∖es).
- The removed amount differs within pairs: at α 0.2 the lower-resource language lies 1.3-3.9 times further along its relative than the reverse (removed share gl∖es vs es∖gl: Llama 0.128/0.071, Apertus 0.131/0.059, Qwen 0.168/0.128; af∖nl vs nl∖af: 0.190/0.125, 0.147/0.038, 0.255/0.166). How much of the damage the amount explains is tested formally below (equal-amount comparison). (Corrected 2026-12-07: an earlier note compared nl∖af with gl∖es across pairs and wrongly suggested the overlap was symmetric.)
- The middle languages do not substitute: removing Catalan from Galician or German from Afrikaans does little. Catalan depends on Spanish more than on Galician.
- Language switching: at high α outputs leave the target language (Qwen af∖nl in-target 0.45 at α 0.6, 0.10 at α 1.0; Llama 0.61 at α 1.0), so the stayed-output COMET understates the damage. Random controls keep in-target ≥ 0.98.
- Common setting: Llama as in the window; Apertus (one block) gives small effects (af∖nl −0.031 at α 1.0) but the same ordering.
- Random controls are small except Qwen af∖nl (−0.118 at α 1.0, against −0.399 real): Afrikaans in Qwen is fragile to any push.

#### Gemma 3 results (scored 2026-12-07, job 4127574; summary and plots rebuilt with four models, three-model versions kept as `full_runs_summary_3models.csv`, `plots_full_3models/`)

- Almost no effect in any direction, either setting: largest real COMET change −0.011 (af∖nl, window, α 1.0; random −0.005) and −0.015 (common); in-target share stays ≥ 0.988.
- **The intervention is about ten times weaker in Gemma than in the other models:** removed share at the window blocks 0.003–0.032, against about 0.02–0.26 for Llama, Apertus and Qwen (gl∖es at α 0.2: 0.009 against 0.13–0.17). So Gemma does not test whether the asymmetry needs a large quality gap: too little was removed to move anything. The ordering gl∖es > es∖gl and af∖nl > nl∖af holds in sign but is of random-control size.
- Layer setting and α were fixed before results and are not changed. Any run with other layers or a larger α for Gemma would be exploratory and labelled so.

#### Where switched outputs go (2026-12-07, `switched_outputs.py`; `lid_check_saved/switched_outputs.csv`, `switched_examples.csv`)

fastText label of the outputs that leave the target language (real ablation, window layers, 2,000 sentences per cell):
- Afrikaans without Dutch: 86–99% of leaving outputs are English in all three models (97–99% at α 1.0; Llama 86% at α 0.6). Llama 39% of outputs leave at α 1.0, Apertus 25%, Qwen 90%.
- Galician without Spanish: Qwen goes to English (76% at α 0.6, 94% at α 1.0; 73% of outputs leave at α 1.0); Apertus mostly English at α 1.0 (80%); **Llama's leaving outputs are mostly "other" (73% at α 1.0), only 4% of outputs in all**, and the same kind of label appears in baselines (about 1% Portuguese). Galician is confused with Portuguese and Spanish by fastText, so Galician "off-target" counts include near-language noise.
- Baselines: 57–86 of 20,000 outputs off target per model, mostly "other" (near-language confusion). Random control at α 1.0: Llama 189, Apertus 371, Qwen 362 of 60,000, mostly "other" or the related language; real ablation: 905, 823 and 4,025 of 20,000, almost all English.
- Some Qwen outputs at high α are empty or degenerate (repeated words), labelled as odd languages by fastText.

#### LLM judge on full-run outputs (sample fixed 2026-12-07; run 2026-12-07, job 4127475)

`build_judge_sample.py` -> `judge_full/` (1,019 cases, seed 42; no condition or fastText label in the judge input). Window setting, directions gl∖es, es∖gl, af∖nl, nl∖af, α 0.6 and 1.0: up to 20 real outputs fastText calls off target and up to 20 it calls in target per cell, plus 20 random-control outputs per cell at α 1.0. Report: `judge_full_report.py`; files in `lid_check_saved/judge_full/`.

Judge: `google/gemma-3-12b-it`, served by ourselves with vLLM 0.16.0 (`run_judge_vllm.sh`, same prompt, temperature 0); all 1,019 verdicts parsed. Not the planned `google/gemma-4-31B-it` (that vLLM cannot load it; the CSCS API key file was gone), so not comparable with the saved-translation judge. Gemma 3 wrote none of the sampled outputs.

| Group | gl∖es | es∖gl | af∖nl | nl∖af |
|---|---|---|---|---|
| Random control: judged mixed language | 0.00 | 0.00 | 0.02 | 0.00 |
| Real, fastText in target: judged mixed | 0.12 | 0.03 | 0.28 | 0.03 |
| Real, fastText in target: judged mixed or not target | 0.14 | 0.14 | 0.33 | 0.03 |

- Under ablation, many Afrikaans outputs that fastText accepts are English-Afrikaans code-mixing (read by hand: e.g. "Deur the course of the game, sal ek the reëls ..."). So the in-target share understates the damage, and the COMET change on "stayed" outputs includes code-mixing. The asymmetry also appears in this independent mixing measure.
- fastText false alarms are common for Galician (Llama gl∖es: 75-85% of flagged outputs are judged Galician), as the switched-output analysis suggested.
- **The judge makes errors:** it called some plainly Spanish outputs English (es∖gl, fastText in target: 14% "mixed or not target" against 3% mixed). Treat its numbers as indicative; no human validation yet. A hand-labelled sample is the missing step.

### Specificity check (design fixed 2026-12-07, before any result)

Question: is the damage specific to the related language, or does removing any language direction hurt the low-resource language? Llama, window blocks 27-30, the 500 layer-selection sentences, α 0.6 and 1.0. Generated gl, af, es, nl; removed: related languages and every language of the other family (18 directions). `run_specificity.sh` -> `spec_runs/`, `specificity_summary.py`. Reading fixed now: if unrelated directions that remove a comparable share do little harm, the effect is relatedness-specific; if they harm as much, it is fragility of the low-resource language.

#### Specificity check: result (job 4127575, 2026-12-07; `lid_check_saved/specificity_summary.csv`)

Llama, 500 layer-selection sentences. COMET change on stayed outputs at α 1.0 (removed share in brackets):

| Generated | Closest high-resource relative | Other same-family | Other family (unrelated), range |
|---|---|---|---|
| gl | es: -0.061 (0.066) | ca: -0.003 (0.038) | -0.002 to -0.003 (0.015-0.024) |
| af | nl: -0.344 (0.088) | de: -0.008 (0.045) | -0.002 to -0.003 (0.016-0.033) |
| es | (removes gl: +0.002, 0.049) | | +0.000 (0.016-0.027) |
| nl | (removes af: -0.010, 0.079) | | -0.001 to 0.000 (0.015-0.022) |

- Unrelated language directions do no measurable harm to gl or af, and no language switching.
- **But they remove 3-6 times less** than the closest relative (their projection is small), so the condition fixed in advance ("unrelated directions that remove a comparable share") is not met. This does not on its own rule out fragility.
- Comparable-share cases inside the data: es∖gl, ca-for-gl and de-for-af remove 0.04-0.05 with no harm; nl∖af removes 0.079 (gl∖es 0.066) with a sixth of the harm. Being in the same family is not enough; the damage is specific to the closest high-resource relative.
- Open: an amount-matched version (subtract the relative's removed amount along an unrelated language's direction), as the random control does with a random direction. Not yet run.

### Amount-matched specificity check (design fixed 2026-12-07, before any result)

`run_matched.sh`: same sentences, layers and α as the specificity check. At each block the amount α(h·v_relative) that ablating the relative removes is subtracted along another-family language's direction (made orthogonal to v_relative; new condition `other_matched` in `ablation_chat.py`), or along a random direction (draw 0). Pairs gl:es, af:nl, es:gl, nl:af; three other languages each. Like the random control, totals are somewhat larger than the real ablation's (conservative).
Reading fixed now: if matched pushes along other languages do much less harm than removing the relative (similar to random), the damage is specific to the relative; if they harm about as much, it is fragility of the low-resource language to pushes in the language subspace.

#### Amount-matched check: result (job 4127887, 2026-12-07; `lid_check_saved/matched_summary.csv`)

COMET change on stayed outputs (in-target share where it moves). "Other" = range over three other-family language directions given the same amount.

| Generated (amount taken from) | α | Removing the relative | Same amount along other languages | Same amount, random |
|---|---|---|---|---|
| gl (es) | 0.6 | -0.023 | -0.012 to -0.017 | -0.003 |
| gl (es) | 1.0 | -0.061 | -0.041 to -0.097 | -0.011 |
| af (nl) | 0.6 | -0.176 | -0.076 to -0.122 | -0.009 |
| af (nl) | 1.0 | -0.344 (in target 0.61) | -0.357 to -0.427 (0.34-0.90) | -0.029 |
| es (gl) | 1.0 | +0.002 | -0.004 to 0.000 | +0.003 |
| nl (af) | 1.0 | -0.010 | -0.099 to -0.293 | -0.009 |

- **By the reading fixed in advance, specificity to the relative is not supported:** equal-sized pushes along other languages' directions harm gl and af about as much as removing the relative (half to two thirds at α 0.6 for af, as much or more at α 1.0), far more than random pushes.
- It is not simply "low-resource fragility" either: the same kind of push also harms Dutch (up to -0.29), whose own relative removal costs -0.01. Only Spanish is robust.
- Caveat noticed after the run (so exploratory): this push is not a removal. The unrelated direction holds 3-6 times less of the activation than the amount subtracted, so it drives the state past zero into the opposite side of that language axis. A removal can never take more than is there, so removal of unrelated directions cannot be matched in amount. The two checks together: real removal of unrelated directions is harmless but small; forced pushes of equal size along them are harmful.
- What stands: the asymmetry of the actual removals (three models); language directions are far more sensitive than random ones; the low-resource language's activations lie much further along its closest relative than along other languages. What does not stand: a claim that only the relative's direction can damage the low-resource language.

#### Primary analysis (section 7), run 2026-12-07 (`primary_analysis.py` -> `lid_check_saved/primary_results.csv`)

The tables and plots above use the "stayed in target" subset, which section 7 calls diagnostic. This is the pre-specified primary: COMET change on all sentences; A(α) = change(higher) - change(lower); sign-flip permutation (10,000), Holm across four pairs.

| A(α=1.0), window (Holm p) | Llama | Apertus | Qwen3-8B | Gemma 3 (extension) |
|---|---|---|---|---|
| es/gl | 0.061 (0.0004) | 0.121 (0.0004) | 0.280 (0.0004) | 0.006 (0.0004) |
| nl/af | 0.391 (0.0004) | 0.278 (0.0004) | 0.445 (0.0004) | 0.011 (0.0004) |
| ca/gl | -0.002 (0.19) | -0.000 (0.83) | **-0.104 (0.0004)** | -0.000 (1.0) |
| de/af | 0.006 (0.0006) | 0.004 (0.009) | 0.024 (0.0004) | 0.000 (1.0) |

- es/gl and nl/af: A positive and significant in all three planned models from α 0.4 (Llama es/gl not at α 0.2).
- ca/gl in Qwen is significantly negative: removing Galician hurts Catalan more than the reverse. A counterexample to a general "higher onto lower" rule.
- de/af is significant but tiny (at most 0.024).

#### Equal-amount comparison (run 2026-12-07, `equal_amount.py` -> `lid_check_saved/equal_amount_results.csv`)

Method written after an informal look, so not blind. Amount = α × removed share; D* = the largest amount both directions of a pair reach; per-sentence COMET change (all sentences) interpolated at D* and D*/2; sign-flip permutation, Holm across four pairs.

| A at D*, window (lower hurt more if positive) | Llama | Apertus | Qwen3-8B | Gemma 3 |
|---|---|---|---|---|
| es/gl | 0.018 | 0.008 | 0.319 | 0.006 |
| nl/af | 0.261 | 0.005 | 0.420 | 0.006 |
| ca/gl | -0.003 (n.s.) | 0.000 (n.s.) | -0.108 | 0.000 (n.s.) |
| de/af | 0.001 (n.s.) | 0.006 | 0.024 | 0.001 (n.s.) |

(All others p = 0.0004.) The absolute-amount version agrees.
- Main pairs: the asymmetry remains at equal amount in all three planned models.
- It shrinks a lot in Apertus (from 0.121 and 0.278 at equal α to 0.008 and 0.005): there most of the raw gap is the larger amount present. Llama es/gl keeps about a third, Llama nl/af two thirds, Qwen all.
- At D*/2 the differences are small; not significant for Llama es/gl and Apertus es/gl and nl/af (share), and for Qwen es/gl with the absolute amount.
- Common setting: Apertus nl/af not significant (p 0.096).

### Mechanism tests (design and reading rules fixed 2026-12-07, before any result; exploratory)

Hypothesis: every direction is (language - English), so all share a "not English" component, and the damage may come from that shared component pushing the model towards English, not from anything specific to the relative.

Common component c, per layer: unit mean of the three unit directions of the OTHER family (for Spanish/Galician: de, nl, af), so it does not use either language of the pair.

1. **Split of the real removal** (`ablation_chat.py` conditions `part_shared`, `part_specific`). Removing the relative subtracts α(h·v)v. With a = v·c, v = a·c + (v - a·c). `part_shared` subtracts only α(h·v)·a·c; `part_specific` only α(h·v)(v - a·c). The two add up to the real removal. Also `--axis_mode common`: ordinary projection removal of c itself. Llama, Apertus, Qwen; window blocks; pairs gl:es, af:nl, es:gl, nl:af; α 0.6, 1.0; 500 layer-selection sentences.
   - Reading, for gl and af, using COMET change on all sentences at α 1.0 (in-target share reported too): shared part >= 2/3 of the real damage and specific <= 1/3 -> shared not-English axis; the reverse -> specific to the relative; anything else -> mixed.
2. **Token readout** (`token_readout.py`): direct effect of each direction on the output vocabulary (unembedding after the final norm weights), mean over window blocks, standardised over the vocabulary. Token sets (500 each) from the baseline outputs and the English sources by log-odds. English-fallback predicts every language direction pushes English tokens down (so removing it pushes them up) about as much as it pushes its own tokens up; a shared-vocabulary account predicts the relative pushes the target's tokens up clearly more than other-family directions do.

### Mirror directions es-from-ca and nl-from-de (design and prediction fixed 2026-12-07, before these two runs)

To complete two more higher-lower pairs, run generate Spanish / remove Catalan and generate Dutch / remove German (`run_mirror.sh`; same 2,000 sentences, α, layer settings, three random draws; Llama, Apertus, Qwen). The other halves (Catalan without Spanish, German without Dutch) are already done.
- Pair Spanish/Catalan (Spanish is Catalan's closest higher-resource relative). Known half: ca-without-es at α 1.0 loses 0.020, 0.036, 0.179. Prediction: Spanish without Catalan loses less.
- Pair German/Dutch (German is higher-resource and Dutch's closest higher-resource relative). Known half: de-without-nl loses about 0. Prediction of the "closest bigger relative" pattern: Dutch without German loses clearly more. If it also loses about 0, the pattern does not hold when the lower member is itself well-resourced.

#### Mechanism tests: results (job 4128569, 2026-12-07; `lid_check_saved/mechanism/`)

COMET change, all sentences, α 1.0 (500 sentences). Generator reproduced 32/32 saved outputs first.

| Generated (relative removed) | Real | Shared part only | Specific part only | Common axis c removed | Verdict by the pre-set rule |
|---|---|---|---|---|---|
| Llama gl / af | -0.067 / -0.404 | -0.006 / -0.054 | -0.039 / -0.201 | -0.002 / -0.006 | mixed / mixed |
| Apertus gl / af | -0.126 / -0.281 | -0.004 / -0.017 | -0.072 / -0.117 | -0.002 / -0.004 | mixed / mixed |
| Qwen gl / af | -0.415 / -0.496 | -0.003 / -0.064 | -0.352 / -0.419 | -0.002 / +0.001 | specific / specific |

- The "shared not-English axis" verdict is met nowhere. The shared part does 1-13% of the real damage, and removing the common axis itself does nothing.
- **Design flaw, noticed after the run:** the parts are very unequal in size. cos(direction, c) is 0.35-0.37 (Llama), 0.25-0.29 (Apertus), 0.21-0.24 (Qwen), so the shared push is only a fifth to a third of the real one and the specific push 93-98% of it. Damage rises steeply with size, so the small shared effect is expected from size alone (e.g. Llama af: shared part, size 0.36, loses 0.054; the whole direction at α 0.4 loses 0.046). The parts also do not add up to the whole (non-linear).
- So: the damage is not mainly carried by what the direction shares with the other family, because that share is small; but per unit of push the shared part is not clearly weaker than the rest.
- Token readout: every language direction lowers English tokens and raises its own; the relative raises the target's tokens more than other-family directions do for nl→af in all three models and es→gl in Llama and Qwen, not Apertus. Both readings get support.
- Mechanism remains open. Together with the amount-matched check, no mechanism claim should be made.

### Grammar minimal pairs (design and prediction fixed 2026-12-07; not yet run with ablation)

Question: does removing the relative damage patterns the language shares with it more than patterns where it differs (pattern transfer), or all alike (general damage)? `grammar_pairs/pairs.tsv` (80 draft pairs, `make_pairs.py`): Galician (shared: adjective gender, verb number; different from Spanish: pronoun after verb, no compound past, preposition contraction) and Afrikaans (shared: verb at end of clause, verb second; different from Dutch: double negation, no verb agreement, past with het ge-). **The sentences were drafted by Claude and need a speaker's check.** `scripts/grammar_pairs.py`: same translation prompt as the main runs; margin = logp(correct) - logp(wrong); ablation at the window blocks on the last prompt token and every answer token, as in generation; none, relative (α 0.6, 1.0), random same amount. Prediction and test are written in the script header. Only speaker-approved pairs enter. The baseline-only check uses no ablation, so sentences can still be corrected without seeing effects.

### Slavic replication (revived 2026-12-07; design and prediction fixed before any Slavic ablation)

Russian, Ukrainian, Belarusian: all six directions, Llama, Apertus, Qwen3-8B, 2,000 evaluation sentences, α 0.2-1.0, three random draws, each model's fixed window layers (the rule of the other families; Slavic layer selection is run and its overlap reported, not used to change layers). The common setting is not run. References as before (50 at COMET-Kiwi >= 0.85). Analysis: the section-7 primary (change on all sentences, A = change(higher) - change(lower), sign-flip, Holm across the three pairs per model and α).
- FineWeb-2 order of resources: ru > uk > be.
- Primary prediction (the thesis hypothesis): removing Russian or Ukrainian from Belarusian hurts it more than removing Belarusian hurts them (A > 0 for ru/be and uk/be).
- "Closest relative" prediction (the post-hoc pattern from Romance and Germanic): for Belarusian, the relative whose direction has the higher cosine with Belarusian's (measured per model before ablation) shows the larger asymmetry.
- Reported whatever the outcome. Known weakness: Qwen's Belarusian is poor at baseline (COMET-Kiwi 0.666).
- Preparation (job 4129293, before any Slavic ablation): direction cosine be-uk vs be-ru: Llama 0.63 / 0.48, Apertus 0.44 / 0.32, Qwen 0.58 / 0.41. **Ukrainian is Belarusian's closest relative in all three models; Russian has the most data.** So "closest" predicts A(uk/be) > A(ru/be); "biggest" predicts the reverse. Slavic layer selection (reported only): Llama and Apertus blocks 29-30, Qwen 32-34, all inside the fixed windows.

#### Slavic replication and mirror directions: results (2026-12-08; `lid_check_saved/new_pairs_results.csv`, `new_pairs_analysis.py`)

All 584 new files scored. COMET change, all sentences, window layers, α 1.0. A = change(higher) - change(lower); Holm within the group, model and α. Higher / lower below are the change in each language when the other's direction is removed.

| Pair (higher / lower) | Llama: higher, lower, A | Apertus | Qwen |
|---|---|---|---|
| ru / be | -0.005, -0.162, 0.157 | -0.008, -0.057, 0.049 | -0.002, -0.206, 0.204 |
| uk / be | -0.029, -0.315, 0.286 | -0.002, -0.017, 0.014 | -0.032, -0.174, 0.142 |
| ru / uk | -0.024, -0.062, 0.038 | -0.003, -0.008, 0.005 | -0.001, -0.355, 0.354 |

- **Primary prediction held:** A > 0 for ru/be and uk/be in all three models, all Holm p < 0.05 at α 1.0; ru/uk too. In Apertus the effects are small (A at most 0.049).
- Random control at α 1.0, Belarusian: -0.019 / -0.057 (Llama, ru / uk removed), -0.005 / -0.007 (Apertus), -0.045 / -0.050 (Qwen); the real removal costs more in all six.
- **"Closest relative" prediction failed:** A(uk/be) > A(ru/be) only in Llama; Apertus and Qwen show the reverse. The difference between the two A values was not itself tested. The post-hoc "closest relative" pattern is not to be claimed.
- Outputs leave Cyrillic (share in Latin script, baseline about 0.001): Llama be without uk 0.98, be without ru 0.36; Qwen be without ru 0.89, be without uk 0.27, uk without ru 0.65; Apertus at most 0.013. fastText labels the switched outputs mostly Polish or English; sampled Llama outputs mix transliterated Belarusian, Polish and English. So in Llama and Qwen a large part of the Slavic damage is loss of the target script and language. (Checked after the results; not pre-specified.)
- Removed share at α 0.2, lower / higher (after the results): es/ca 1.6-1.9, de/nl 2.2, 0.6, 1.5, ru/be 1.55, 0.37, 1.42, uk/be 1.21, 0.89, 1.24, ru/uk 0.96, 0.43, 2.08 (Llama, Apertus, Qwen). So the lower-resource language does not always lie further along its relative; in Apertus Slavic it does not, and A is still positive.
- **Mirror, es/ca: prediction held.** Spanish without Catalan loses about 0 (-0.000, -0.001, -0.001) against Catalan without Spanish -0.020, -0.036, -0.179; A = 0.020, 0.035, 0.177, all significant.
- **Mirror, de/nl: prediction failed.** Dutch without German loses about 0 (-0.002, -0.000, -0.009). A is significant only in Qwen (0.007). By the rule written beforehand, the pattern does not hold when the lower member is itself well-resourced.

### Predictive analysis (specified 2026-12-03, before any evaluation result)

Aim: show that the damage to the generated language can be predicted from relatedness, resource gap and removed dose, not only described for single pairs.

- Unit: one row per (model, direction, α, layer setting). Directions: the 10 in `run_full.sh`.
- Outcomes (both reported): (a) change in COMET-Kiwi against the baseline on the sentences that stay in the target language; (b) share of outputs staying in the target language. Language-switching and quality loss are kept apart.
- Predictors (fixed now):
  1. relatedness: cosine between the generated language's and the removed language's directions, mean over the window blocks (`scripts/direction_cosines.py`, `lid_check_saved/direction_cosines.csv`);
  2. resource gap: log of the removed language's size over the generated language's size, from one public corpus-size table per language (source and fetch date recorded in this file before fitting; for Apertus also its documented data share, as a check);
  3. removed dose: α times the logged `removed_share_prompt` (equal-dose comparison);
  4. α.
- Model: linear model of the outcome on α, α×relatedness, α×resource gap and α×removed share, with a model effect (Llama, Apertus, Qwen). Reference model: α and α×removed share only. Reported: R², and whether the extra predictors improve held-out error.
- Validation: leave-one-direction-out and leave-one-language-out cross-validation; no tuning on the held-out folds; the random control is analysed the same way and should predict nothing.
- Limit: 6 languages and 10 directions are too few for a strong held-out claim. A real test needs added language families (for example Slavic, Indic), listed as follow-up.
- Rules: predictors, outcomes and model form are fixed here; no predictor is added or dropped after seeing results; any extra analysis is labelled exploratory.

**Resource source (recorded 2026-12-07, before fitting):** estimated tokens per language in FineWeb-2 (the swiss-ai quality-filtered, robots-filtered copy), counted with the Apertus tokenizer by `estimate_languages.py` (earlier work; file `earlier_work/language_estimates_with_ratios.json`, dated 2026-03-25, before any result here). es 45.98 billion, ca 443.6 million, gl 70.3 million, de 52.49 billion, nl 14.38 billion, af 102.7 million. Resource gap = natural log of (removed language's tokens / generated language's tokens). Leave-one-language-out holds out every direction that generates that language (defined 2026-12-07). Gemma 3 is not in the pre-specified three-model fit; it is added later as a labelled extension.

First observation (not a result): the cosine between related directions is high (es–gl 0.63, nl–af 0.71 for Llama; Qwen 0.72 and 0.70; Apertus 0.54 and 0.60) and about 0.2 to 0.35 across families. The model with the highest cosines (Qwen) showed the strongest effects and the lowest (Apertus) the weakest in the 50-sentence tests; three models cannot establish a relation.

#### Predictive analysis: result (run 2026-12-07, `predictive_analysis.py` -> `predictive_results.csv`)

150 rows per setting (3 models, 10 directions, 5 α). Held-out error is RMSE; the outcome's standard deviation is 0.073 (COMET change) and 0.137 (in-target share).

| Window, real ablation | R² in-sample | Leave-one-direction-out | Leave-one-language-out |
|---|---|---|---|
| COMET change, reference (α, α×removed) | 0.48 | 0.0711 | 0.0709 |
| COMET change, full (+relatedness, +gap) | 0.59 | 0.0697 | 0.0740 |
| In-target share, reference | 0.35 | 0.134 | 0.134 |
| In-target share, full | 0.47 | 0.136 | 0.145 |

- **Negative result:** relatedness and resource gap raise in-sample fit but do not improve held-out prediction (2% better leaving out a direction for COMET, worse otherwise), and held-out error is about as large as the outcome's spread. The common setting gives the same picture. No predictive claim can be made from these 10 directions and 6 languages.
- Coefficient signs are as hypothesised (more related, and removing a larger language from a smaller one, go with more damage), in-sample only.
- Random control: effects are about a tenth the size and the added predictors do not help.

### Shared-versus-unique pilot (2026-12-03, Llama, 50 layer-selection sentences)

New option `--axis_mode` in `ablation_chat.py`: `full` (the axis language's direction), `unique` (the part of it orthogonal to the generated language's own direction) and `target` (the generated language's own direction). Run: `scripts/run_modes_pilot.sh`; scoring: `scripts/score_modes.py`, `scripts/lid_modes.py`; results in `lid_check_saved/test_modes_summary.csv` and `test_modes_lid.csv`. Diagnostic, not a result.

- unique: no loss at α 0.2, 0.4, 0.5 in any of the four directions (COMET change between −0.002 and +0.012, inside about two standard errors; 49–50 of 50 in the target language). The damage from removing the related language's direction therefore comes through the part that overlaps with the generated language's own direction.
- target: removing the generated language's own direction is far more damaging than removing the related one (at α 0.5: gl −0.52, af −0.52, es −0.31, nl −0.34) and outputs switch to English (in target at α 0.5: gl 1/50, af 2/50, es 32/50, nl 35/50).
- Removed share of the state along the own direction is larger for the lower-resource language (gl 0.25–0.37, af 0.27–0.40, against es 0.15–0.22, nl 0.18–0.27).
- Equal delivered dose does not collapse the curves onto one (own-direction removal: es at dose ≈0.076 loses 0.31, gl at ≈0.074 loses 0.01), so dose alone does not explain the difference in this pilot; one model, 50 sentences, far too small to conclude. The full run (finer α, 2,000 sentences, logged dose) decides this.

### Candidate third family: Russian, Ukrainian, Belarusian (baseline check, 2026-12-03)

Reason: a third language family makes the predictive analysis a real held-out test (fit on Romance and Germanic, predict Slavic) and lets the paper be framed on European languages. COMET-Kiwi lists `ru`, `uk` and `be` in its model card (`README.md` of `Unbabel/wmt22-cometkiwi-da`, lines 76, 94 and 13). The list is the encoder's language list, not proof of quality-estimation accuracy, so the metric was tested.

- Data: 200 sentences from `splits/reference.csv` only (evaluation and layer-selection sets untouched), chat-template prompt as for the other languages, Llama, Apertus and Qwen3-8B. Scripts: `run_slavic_baseline.sh`, `slavic_lid.py`, `slavic_comet.py`; results `lid_check_saved/slavic_lid.csv` and `slavic_comet.csv`.
- Language: 200/200 in the target language for every model and language; Belarusian outputs read as Belarusian, none labelled Russian or Ukrainian.
- COMET-Kiwi (real / words shuffled / paired with the wrong sentence; share of outputs ≥ 0.85):

| Model | ru | uk | be |
|---|---|---|---|
| Llama | 0.853 / 0.39 / 0.38; 73% | 0.844 / 0.43 / 0.42; 65% | 0.778 / 0.40 / 0.38; 29% |
| Apertus | 0.865 / 0.40 / 0.39; 82% | 0.861 / 0.44 / 0.42; 78% | 0.835 / 0.42 / 0.40; 58% |
| Qwen3-8B | 0.857 / 0.40 / 0.39; 78% | 0.837 / 0.43 / 0.41; 61% | 0.666 / 0.38 / 0.35; 10% |

- The metric separates real from bad outputs in all three languages: the real output beats the mismatched one for at least 99.5% of sentences, and the negative controls score about 0.35–0.44.
- Belarusian quality: good for Apertus, moderate for Llama, poor for Qwen (its outputs are partly nonsense). References need sentences with COMET-Kiwi ≥ 0.85; with 10% above that, Qwen's Belarusian reference needs the 815-sentence reference pool (about 80 sentences), still enough for 50.
- Decision: Russian–Ukrainian–Belarusian is viable (high, middle, low resource, like es–ca–gl and nl–de–af). Fallback Czech–Slovak not needed.
- Still to do, same rules as the other families: translations of the 815 reference and 500 layer-selection sentences; continuation prompts in each language (wording to be checked by a speaker of each language); 50-sentence references at COMET-Kiwi ≥ 0.85; layer selection by the same rule; then ablation runs with the random control.
- **Dropped (2026-12-04):** the Slavic family is not used in this paper. Work stopped after the baseline check, the translations and the Llama and Apertus references (`references-slavic-llama/`, `references-slavic-apertus/`, kept but unused). No Qwen references, layer selection or ablation runs were made. The predictive analysis stays on Romance and Germanic, with the limit noted above.

### Fourth model: Gemma 3 12B instruction-tuned (decided 2026-12-04, before any Gemma ablation)

`google/gemma-3-12b-it`, revision `96b6f1ec`. Gemma 4 is not supported by the installed transformers (4.57.6).

- Baseline check (job 4104354, 200 reference sentences): in the target language 98–100%; COMET-Kiwi es 0.879, ca 0.861, gl 0.860, nl 0.876, de 0.860, af 0.834; negative controls 0.35–0.44; the real output beats the mismatched one for 100% of sentences. Results `lid_check_saved/gemma_lid.csv`, `gemma_comet.csv`.
- Gemma's quality gap between the related languages is small (es–gl 0.02, nl–af 0.04), so it is a test of whether the asymmetry needs a large resource gap.
- Build (job 4106429, `run_gemma_build.sh`), same rules as the other models:
  1. baseline translations of the reference (815) and layer-selection (500) sets with the chat template (`ablation_chat_gemma.py`);
  2. COMET-Kiwi → `translations/gemma3/` (`gemma_prepare.py`);
  3. references: 50 per language at ≥ 0.85, seed 42, English from the Spanish sample, neutral continuation prompts → `references-gemma3/` (`build_gemma_refs.py`);
  4. layer selection, sigma 0.25, final index excluded (`layer_selection.py`) for the common setting; window setting by `layer_window.py`.
- `layer_window.py` writes the window rule as code. On the existing projections it gives exactly the windows in use (Llama and Apertus blocks 27–30, Qwen 31–34). Candidates are the second half of the indices, as in the selection rule.
- Gemma has 48 blocks against 32–36 for the others, so a 4-block window is a smaller share of its depth. Kept at 4 so every model has the same width; say so.
- Build results (job 4107058, 2026-12-04; first attempt 4106429 stopped because `translations/gemma/` and `references-gemma/` already held old Gemma-7B files, so the new outputs are named `gemma3`; nothing was overwritten):
  - Reference-set translations passing COMET-Kiwi ≥ 0.85: es 746, ca 637, gl 611, de 674, nl 740, af 504 of 815. Directions (49, 3840).
  - Layer selection (sigma 0.25, final index excluded): Romance es 37, 41–47 and ca 41–47 → 41–47; Germanic nl 38–47, but de 26, 28–37, 42 (German peaks in the middle layers, unlike every other pair in any model) → 42. No fallback.
  - **Common setting: index 42, block 41** (one block, as for Apertus).
  - **Window setting: indices 44–47, blocks 43–46** (`layer_selection_v2/gemma3_window.json`). Index 47 is the last allowed (48 is after the final normalisation), so the window sits at the top of the stack; mean normalised curve 0.68–0.82 there.
  - sigma 0.5: Romance 42–47; Germanic falls back to nl 38–47. Including the final index changes nothing.
- Then: full run with the same directions, α values, sentences and random-control draws, both settings.

## 4. Generation

- Apply each model's chat template; one prompt wording asking for one sentence.
- Same script and settings for baseline and ablated runs.
- Write to new output folders.
- `scripts/ablation_chat.py`: chat template, prompt date pinned to 2024-07-26,
  sentences ordered by a seeded hash of the text (seed 42), the same set for
  every language and model.
- The saved translations are not used as the α = 0 baseline.
- Evaluation sentences: proposed as one random set of at least 2,000, the same
  for every language and model, with no filtering on COMET-Kiwi or language ID.
  Fix the size before seeing results.
- Layer-selection sentences are kept out of evaluation.

The pilot passes if outputs are single translations, without loops or added
notes, and the target-language rate is close to that of the saved translations.

## 5. Language and output checks (`scripts/lid_check.py`)

1. fastText language ID on every output.
2. Rules flag: empty, off-target, confidence below 0.70, added note, repetition,
   multiple lines, output identical to the source.
3. All unsure (flagged) cases go to an LLM judge (`scripts/lid_judge.py`), with
   a sample of 200 unflagged cases per run for comparison.
4. Report agreement between fastText and the judge, separately for flagged and
   unflagged rows. Agreement is not accuracy.

No hand labelling and no speaker validation: state this in Limitations. The flag
thresholds and note patterns are initial choices and have not been validated. A
flag is a reason to look, not proof of an error.

```bash
python lid_check.py check --out <new_folder> <csv files>
python lid_judge.py judge --dir <new_folder> --model <judge model>
python lid_judge.py report --dir <new_folder>
```

### LLM judge

- Model: `google/gemma-4-31B-it` (not evaluated here); report the prompt (`build_prompt` in the script).
- Input: id, target, source, output; no condition or fastText label.
- Fields: main language, in target, mixed, is a translation, extra text.
- Confirm that data and cluster rules allow sending text to an outside service,
  if one is used.

## 6. Saved translations: automatic check results

5,000 sentences per language. A flag is not a confirmed error.

| Model | Files | Target-language share | Flagged | Output folder on Clariden |
|---|---|---|---|---|
| Llama 3.1 8B + Apertus 8B | 12 | 98.5–100% | 396 of 60,000 | `lid_check_saved/` |
| Qwen3-8B | 6 | 98.0–100% | 250 of 30,000 | `lid_check_qwen/` |

Galician has the highest flagged share for Llama (3.0%) and Apertus (2.0%).

### LLM judge results (2026-12-01)

Judge: `google/gemma-4-31B-it` through `https://api.inference.cscs.ch/v1`,
temperature 0. All 1,046 selected cases returned a parsed verdict first time.

| Set | Group | Cases | Same target-language decision | Judge: in target, fastText: not |
|---|---|---|---|---|
| Llama + Apertus | flagged | 396 | 255 | 140 |
| Llama + Apertus | unflagged sample | 200 | 200 | 0 |
| Qwen | flagged | 250 | 135 | 111 |
| Qwen | unflagged sample | 200 | 200 | 0 |

Most disagreements are Galician and Afrikaans. Judge says out of target: 42 of
the 396 flagged (Llama + Apertus), 43 of the 250 flagged (Qwen). Agreement is not
accuracy; no human validation.

## 7. Analysis plan

- Primary: paired change in COMET-Kiwi from α = 0, all sentences.
- A(α) = change(generate higher-resource) minus change(generate lower-resource).
- Test: sign-flip permutation on shared sentences, Holm correction across pairs.
- Report target-language, ablated-language and English shares for every condition.
- Secondary: sentences in the target both before and after ablation. This subset
  depends on the ablated output, so it is diagnostic, not causal.

## 8. Where to run

Small checks on the Clariden login node. Big jobs with `--account=a0272`.

## 9. Open items

- [x] Run the pilot with `scripts/ablation_chat.py` (passed).
- [x] Reference samples verified and split created.
- [x] Judge run on the unsure cases (saved translations).
- [x] Llama and Apertus weights restored in `$SCRATCH/hf_cache` (2026-12-01,
      4 readable shards each, not yet loaded). Revisions: Llama `0e9e39f2`,
      Apertus `b946d404` (chosen from cache dates; use by earlier runs not
      confirmed).
- [ ] Map Apertus column `source` to `sentence` (the batched script reads `sentence`).
- [ ] Confirm how the saved Apertus translations were prompted.
- [ ] Choose and record one reference folder per model.
- [ ] Verify layer indexing, and that the block 31 direction matches the state
      the hook changes (before or after final normalisation).
- [ ] Norm-matched random control; unrelated-language control if time allows.
- [ ] Geometry result in both projection directions, or drop the claim.
- [ ] Revoke the Hugging Face tokens written into shell scripts on Clariden.
- [ ] Copy the files needed for release into one subfolder, without tokens.
- [ ] Fix the Arditi et al. reference and remaining draft placeholders.

## 10. Log

| Date | Event |
|---|---|
| 2026-12-01 | `scripts/lid_check.py` written and tested on dummy data with a stand-in model |
| 2026-12-01 | Saved Llama and Apertus translations checked on the login node |
| 2026-12-01 | Saved Qwen3-8B translations checked on the login node |
| 2026-12-01 | Baseline pilot passed for all three models (job 4081995) |
| 2026-12-01 | Layer-selection rule fixed and job 4082361 submitted |
| 2026-12-02 | Layer selection completed for all three models (job 4082361) |
| 2026-12-02 | Layers set to the common set across families per model |
| 2026-12-02 | Two layer settings fixed before ablation: window (primary) and common (sensitivity) |
| 2026-12-02 | Small ablated test finished (job 4088064): hooks work; Qwen breaks at α 0.5; exit code 1 on the Qwen task explained (shell `&&` as last line) |
| 2026-12-02 | Dose and control tests on 50 sentences (α 0.1–1.0), language ID on all outputs |
| 2026-12-03 | Full-run design fixed: 2,000 sentences, α 0 / 0.2–1.0, 3 random draws; `run_full.sh` written and tested on 16 sentences |
| 2026-12-03 | Predictive analysis specified (relatedness, resource gap, removed dose); direction cosines computed for all pairs and models |
| 2026-12-03 | Shared-versus-unique pilot (Llama): unique part of the related direction causes no loss; damage comes through the overlap with the generated language's own direction |
| 2026-12-03 | Slavic baseline check (ru, uk, be): metric valid, language correct, Belarusian quality varies by model; family viable |
| 2026-12-03 | Interruption on Clariden around 17:10–17:52: running tasks stopped mid-run (marked COMPLETED without finishing), later extension tasks failed within seconds without a log (exit 0:53), the login-node Slavic chain hung. Cause not confirmed; looks system-side |
| 2026-12-04 | All 314 full-run files checked (2,000 rows, 2,000 distinct sentences each). Unfinished tasks resubmitted (jobs 4104348 core 31–33 and 40–43, 4104349 extension); finished files are skipped. Slavic rest (Qwen references, layer selection) and Gemma 3 12B baseline check moved to Slurm (jobs 4104353, 4104354); Gemma check had failed on the login node with GPU out-of-memory |
| 2026-12-04 | Cause of the interruption: home directory over its 50 GB limit. Old Qwen hidden states (`hidden_states/`, `hidden_states_2/`, 19 GB) moved to `$SCRATCH/thesis-final-archive/` after a checksum check; home at 32 GB; held jobs released. Slavic job 4104353 failed (script missing after the quota error) |
| 2026-12-04 | Slavic family dropped (author's decision); resubmitted job 4106252 cancelled before it ran |
| 2026-12-04 | Gemma 3 12B baseline check passed; Gemma build submitted (job 4106429): translations, scoring, references, layer selection |
| 2026-12-04 | Gemma build done under `gemma3` names (job 4107058): window blocks 43–46, common block 41. Full run complete (1,030 files verified); scoring submitted (job 4107104, `score_full.py`) |
| 2026-12-07 | Gemma support merged into `ablation_chat.py` (old versions kept as `ablation_chat_prev.py`; the file is identical to the Gemma version used for the Gemma runs); regression job 4127023 reruns 16 Llama sentences against saved outputs. `thesis-final` reorganised: 207 old entries moved (not deleted) into `earlier_work/`, list in `earlier_work/MOVED.txt`; Slavic files in `earlier_work/slavic_dropped/`. Switched-output analysis done; judge sample built, judge not run (no API key file) |
| 2026-12-07 | Judge run on our own vLLM server (Gemma 3 12B); tokenizer warning shown harmless; predictive analysis run (negative held-out result). Gemma scoring moved to the debug partition (job 4127529); specificity check (unrelated-language directions, `run_specificity.sh`, design fixed before results) queued behind it with the merge regression test |
| 2026-12-07 | Specificity check done (job 4127575). Merged generator confirmed: 32 of 32 outputs identical to the saved run for baseline, real and random (job 4127767; a first 16-sentence test differed only because the batch size changed). Gemma scored (job 4127574) |
| 2026-12-07 | Amount-matched check done (job 4127887): specificity to the relative not supported under the pre-set reading. Generator with `other_matched` reproduced 32/32 saved outputs |
| 2026-12-04 | Gemma 3 full run submitted (job 4107198, `run_full.sh` tasks 50–69): same 10 directions, α, 2,000 sentences, 3 random draws; window blocks 43–46, common block 41; English sentences from the Llama file |
| 2026-12-08 | Slavic and mirror runs scored and analysed; Slavic primary prediction held, "closest relative" prediction did not; Slavic family is part of the paper again |
