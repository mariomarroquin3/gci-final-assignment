"""Run the whole pipeline in dependency order.

    python scripts/run_all.py                    # features -> ... -> slides (needs data/processed/merged_raw.parquet)
    python scripts/run_all.py --from modeling    # resume from a step
    python scripts/run_all.py --with-eda         # also rebuild merged_raw.parquet from data/raw/*.csv
    python scripts/run_all.py --with-optimize    # also run the Optuna search (slow, ~30+ min)
    python scripts/run_all.py --with-parsimony   # also run the top-k / contract-cycle CV (~10 min)
    python scripts/run_all.py --with-smote       # also run the SMOTE leakage experiment (needs GCI_DATA=<csv folder>)

The executed notebook is built separately (see README): build_notebook.py + jupyter nbconvert --execute.
"""
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
STEPS = [  # (name, script, opt-in flag or None)
    ("eda", "eda_full.py", "--with-eda"),
    ("data_quality", "data_quality.py", None),
    ("features", "features.py", None),
    ("modeling", "modeling.py", None),
    ("optimize", "optimize.py", "--with-optimize"),
    ("train_final", "train_final.py", None),
    ("shap", "shap_analysis.py", None),
    ("deep", "analysis_deep.py", None),
    ("roi_model", "roi_model.py", None),
    ("roi_prevalence", "roi_prevalence.py", None),
    ("roi_profit", "roi_profit_targeting.py", None),
    ("smote", "smote_leakage_experiment.py", "--with-smote"),
    ("parsimony", "parsimony_cv.py", "--with-parsimony"),
    ("segments", "segment_signals.py", None),
    ("insights", "insights.py", None),
    ("validation", "validation_checks.py", None),
    ("monitoring", "monitoring.py", None),
    ("figures", "figures_en.py", None),
    ("slides", "build_slides.py", None),
]

args = sys.argv[1:]
start = args[args.index("--from") + 1] if "--from" in args else STEPS[0][0]
names = [s[0] for s in STEPS]
if start not in names:
    sys.exit(f"unknown step {start!r}; choose from {names}")

for name, script, flag in STEPS[names.index(start):]:
    if flag and flag not in args:
        print(f"[skip] {name} (opt-in: {flag})")
        continue
    print(f"[run ] {name}: {script}", flush=True)
    cmd = [sys.executable, str(SCRIPTS / script)]
    if name == "smote" and "GCI_DATA" not in os.environ:
        sys.exit("set GCI_DATA to the folder with Client.csv and 'Record (1).csv' for --with-smote")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"step {name} failed (exit {r.returncode})")
print("pipeline OK")
