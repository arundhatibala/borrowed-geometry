# Pipeline files (current work)

Main location: Clariden, `~/thesis-final` (home directory, not scratch). Jobs run from there and use paths relative to it, so files stay in place until the runs finish. `~/thesis-final/project/` holds the methodology, a copy of every script and the summary results. Model weights and the COMET-Kiwi checkpoint are in `$SCRATCH/hf_cache`, which can be purged; they can be downloaded again.

Everything else in `~/thesis-final` is from earlier work and is not used by the current pipeline.

The home directory has a 50 GB limit. On 2026-12-04 the old Qwen hidden states (`hidden_states/`, `hidden_states_2/`, 19 GB, used only by the old probe scripts) were moved to `$SCRATCH/thesis-final-archive/` to free space. Scratch can be purged; they can be recomputed with `extract_hidden_states.py`.

Reorganised 2026-12-07: everything the current pipeline does not use was moved (not deleted) into `~/thesis-final/earlier_work/`; `earlier_work/MOVED.txt` lists every move so it can be undone, and `earlier_work/slavic_dropped/` holds the dropped Slavic work. Scripts still run from `~/thesis-final` with relative paths, so they stay at the top level.

## Inputs

| Path | What | Made by |
|---|---|---|
| `translations/llama/translations_{code}_llama-3.1-8b_scored.csv` | Saved Llama translations (also the source of the English sentences) | earlier work |
| `translations/apertus/translations_{name}_apertus-8b-instruct-2509.csv` | Saved Apertus translations | earlier work |
| `translations/qwen/translations_{name}_qwen3-8b.csv` | Saved Qwen3-8B translations | earlier work |
| `references-llama/`, `references-qwen/` | Llama and Qwen directions (verified) | earlier work, `verify_reference_samples.py` |
| `references-apertus-50/` | Apertus directions, rebuilt | `extract-ref-apertus.py` |
| `reference_samples/` | Recovered reference sentences for Llama and Qwen | `verify_reference_samples.py` |

## Sentence split

| Path | What | Made by |
|---|---|---|
| `splits/reference.csv` | 815 sentences behind any direction (never evaluated) | `make_split.py` |
| `splits/layer_selection.csv` | 500 sentences for layer selection and all tests | `make_split.py` |
| `splits/evaluation.csv` | 3,685 held-out sentences; the full run uses the first 2,000 (set id 92139ebfe29e) | `make_split.py` |
| `splits/manifest.json` | Sizes and ids of the three sets | `make_split.py` |

## Layers and directions

| Path | What | Made by |
|---|---|---|
| `layer_selection_v2/{model}.json`, `{model}_projections.csv` | Layer selection, Romance and Germanic | `layer_selection.py` |
| `layer_selection_v2/{model}_slavic.json` | Layer selection, Slavic (in progress) | `layer_selection_slavic.py` |
| `direction_cosines.csv` | Cosine between every pair of language directions | `direction_cosines.py` |
| `references-slavic-{model}/` | Russian, Ukrainian, Belarusian directions (in progress) | `build_slavic_refs.py` |

## Tests (50 layer-selection sentences; diagnostic only)

| Path | What | Made by |
|---|---|---|
| `test_ablate/` | First ablation test, α 0.1 and 0.5 | `run_test_ablate` (Slurm job 4088064) |
| `test_dose/`, `test_dose_scored/`, `test_dose_summary.csv` | Real ablation, α 0.1 to 1.0 | `run_dose.sh`, `run_dose_fine.sh`, `score_dose.py` |
| `test_control/`, `test_control_scored/`, `test_control_summary.csv` | Random control, same settings | `run_control.sh`, `run_control_fine.sh`, `score_control.py` |
| `test_lid_summary.csv` | Language check of the dose and control tests | `ablation_lid_summary.py` |
| `test_modes/`, `test_modes_summary.csv`, `test_modes_lid.csv` | Shared-versus-unique pilot (Llama) | `run_modes_pilot.sh`, `score_modes.py`, `lid_modes.py` |
| files ending `_prev` | Earlier versions kept as backup | renamed, not deleted |

## Full run

| Path | What | Made by |
|---|---|---|
| `full_runs/{model}/none/` | Baselines (α 0) | `run_full.sh` |
| `full_runs/{model}/{window,common}/real/` | Real ablation, α 0.2 to 1.0 | `run_full.sh` |
| `full_runs/{model}/{window,common}/random{0,1,2}/` | Random control, three draws | `run_full.sh` |
| `logs/fullcore_4097052_*.out`, `logs/fullext_4097053_*.out` | Logs of the two arrays | Slurm |

## Scoring and checks of the full run

| Path | What | Made by |
|---|---|---|
| `full_runs_scored/` | Every full-run file plus language ID and COMET-Kiwi columns | `run_score_full.sh`, `score_full.py` |
| `full_runs_summary.csv` | One row per file: in-target share, COMET change against baseline, removed share | `summarise_full.py` |
| `plots_full/` | Dose curves (COMET, in-target share, all directions), window and common | `plot_full.py` |
| `switched_outputs.csv`, `switched_examples.csv` | Which language outputs switch to | `switched_outputs.py` |
| `judge_full/` | 1,019 sampled outputs and the judge's verdicts (Gemma 3 12B on our own vLLM server) | `build_judge_sample.py`, `run_judge_vllm.sh`, `env_vllm_judge.toml`, `judge_full_report.py` |
| `primary_results.csv` | Pre-specified primary analysis with permutation tests | `primary_analysis.py` |
| `equal_amount_results.csv` | Both directions of each pair compared at the same removed amount | `equal_amount.py` |
| `predictive_results.csv` | Pre-specified predictive analysis | `predictive_analysis.py` |
| `spec_runs/`, `spec_runs_scored/`, `specificity_summary.csv` | Specificity check (done) | `run_specificity.sh`, `specificity_summary.py` |
| `spec_runs/llama/window/{other,random0}/`, `matched_summary.csv` | Amount-matched check | `run_matched.sh`, `matched_summary.py` |
| (no output) | Tokenizer warning check | `check_comet_tokenizer.py` |
| `test_merge/` | Regression test of the merged generator (Llama, 16 sentences) | `run_reg_merge.sh`, `reg_compare.py` |

## Slavic family (dropped 2026-12-04)

Moved to `earlier_work/slavic_dropped/`: baseline check, translations, scripts, and the Llama and Apertus references.

## Gemma 3 12B (fourth model)

| Path | What | Made by |
|---|---|---|
| `gemma_baseline/`, `gemma_lid.csv`, `gemma_comet.csv` | Baseline check, 200 reference sentences | `run_gemma_baseline.sh` (job 4104354) |
| `gemma_tr/gemma/{reference,layer_selection}/` | Translations of the reference and layer-selection sets | `run_gemma_build.sh` (job 4106429) |
| `translations/gemma3/` | Same, scored with COMET-Kiwi, in the other models' format | `gemma_prepare.py` |
| `references-gemma3/` | Gemma directions | `build_gemma_refs.py` |
| `layer_selection_v2/gemma3.json`, `gemma3_projections.csv`, `gemma3_window.json` | Layer selection (common) and window setting | `layer_selection.py`, `layer_window.py` |

Gemma support is merged into `ablation_chat.py` (2026-12-07); the earlier version is `ablation_chat_prev.py`. The Gemma full run is in `full_runs/gemma3/` (410 files); its scoring job is queued.

## Shared code

| Script | Role |
|---|---|
| `ablation_chat.py` | Generation with the chat template: baseline, real ablation, random control, axis modes; logs the removed amount |
| `lid_check.py`, `lid_judge.py` | fastText language ID and flags; LLM judge through the CSCS API |
| `reference_convergence.py` | Model names, revisions and file patterns used by other scripts |
