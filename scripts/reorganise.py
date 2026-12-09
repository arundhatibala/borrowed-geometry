#!/usr/bin/env python3
"""Tidy ~/thesis-final: move everything the current pipeline does not use into earlier_work/ (a rename on the
same filesystem; nothing is deleted or copied, and earlier_work/MOVED.txt lists every move so it can be undone).

Kept in place (the pipeline runs from this folder with relative paths):
  - any top-level name that a current pipeline script mentions (scripts in project/scripts/)
  - the explicit keep list below (current outputs, inputs, logs, project/)
Slavic work (dropped 2026-12-04) goes to earlier_work/slavic_dropped/.
Usage:  python reorganise.py          dry run, prints the plan
        python reorganise.py --apply  moves
"""
import glob, os, re, shutil, sys

ROOT = os.path.expanduser("~/thesis-final")
os.chdir(ROOT)
APPLY = "--apply" in sys.argv
scripts = glob.glob("project/scripts/*")
text = ""
for p in scripts:
    try:
        text += open(p, errors="ignore").read() + "\n"
    except IsADirectoryError:
        pass
script_names = {os.path.basename(p) for p in scripts}

KEEP = {"project", "logs", "earlier_work", "full_runs", "full_runs_scored", "full_runs_summary.csv", "plots_full",
        "judge_full", "switched_outputs.csv", "switched_examples.csv", "translations", "reference_samples", "splits",
        "layer_selection_v2", "direction_cosines.csv", "references-llama", "references-qwen", "references-apertus-50",
        "references-gemma3", "gemma_baseline", "gemma_tr", "gemma_lid.csv", "gemma_comet.csv", "gemma_lid_prev.csv",
        "gemma_comet_prev.csv", "ablation_chat_prev.py", "ablation_chat.py", "lid_check_qwen", "lid_check_saved",
        "env.toml", "__pycache__"}
SLAVIC = {"slavic_baseline", "slavic_tr", "slavic_tr_scored", "slavic_lid.csv", "slavic_comet.csv", "slavic_lid.py",
          "slavic_comet.py", "slavic_score.py", "slavic_chain.sh", "slavic_rest.sh", "run_slavic_baseline.sh",
          "run_slavic_translate.sh", "build_slavic_refs.py", "layer_selection_slavic.py",
          "references-slavic-llama", "references-slavic-apertus"}
plan = []
for name in sorted(os.listdir(".")):
    if name in KEEP or name.startswith("."):
        continue
    if name in SLAVIC:
        plan.append((name, "slavic_dropped"))
    elif name in script_names or (name.startswith("test_") and not name.startswith("test_lang")) or \
            name in ("lid_check.py", "lid_judge.py", "reference_convergence.py") or re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])", text):
        continue
    else:
        plan.append((name, "."))
print(f"{len(os.listdir('.'))} top-level entries; {len(plan)} to move into earlier_work/")
for name, sub in plan:
    print("  ", name, "->", "earlier_work/" + (sub + "/" if sub != "." else ""))
if not APPLY:
    sys.exit("dry run only")
os.makedirs("earlier_work/slavic_dropped", exist_ok=True)
with open("earlier_work/MOVED.txt", "a") as log:
    for name, sub in plan:
        dest = os.path.join("earlier_work", sub, name)
        if os.path.exists(dest):
            print("SKIP (exists)", dest)
            continue
        os.rename(name, dest)
        log.write(f"{name}\t{dest}\n")
print("moved", len(plan), "entries; undo: for each line in earlier_work/MOVED.txt, mv the second path back to the first")
