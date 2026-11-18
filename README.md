# GCI Final Assignment — Telecom Churn: Data-Driven Device Refresh Proposal

Final capstone project for **GCI (Global Consumer Intelligence) World 2026**, Data Science & AI program of the Matsuo-Iwasawa Laboratory, The University of Tokyo.

**Brief.** Acting as an associate on a proof-of-concept (PoC) engagement for an anonymous wireless operator ("Company A", ~100k subscribers), turn raw usage, billing and account data into a **business proposal with quantified impact** — not just a model.

**Proposal.** A model-targeted **Device Refresh program**: rank all customers by churn risk with XGBoost, and match the retention offer to each customer's driver (device upgrade with financing + trade-in for old-handset customers, alternative offers otherwise). Validated with a transparent ROI model and a phased A/B pilot plan to measure true uplift before scaling.

## Key results

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (most-frequent) | 0.504 | 0.500 | — | — | — |
| Logistic Regression | 0.598 | 0.631 | 0.594 | 0.594 | 0.594 |
| Random Forest | 0.624 | 0.676 | 0.617 | 0.639 | 0.628 |
| **XGBoost (chosen, in `models/`)** | **0.641** | **0.697** | **0.634** | **0.649** | **0.641** |
| LightGBM | 0.638 | 0.696 | 0.631 | 0.652 | 0.641 |

- The target is near 50/50 and per-customer signal is weak → the model is used as a **ranking tool**: the top risk decile contains **~79% real churners** (84.7% in the top 5%).
- **Economics** (assumptions stated in `outputs/metrics/roi_summary.txt`): a fixed top-10% campaign yields **~$250k net per period, ~192% ROI on the balanced sample**, but loses money at realistic 2–6% churn (see `PROPOSAL.md`); the revised proposal uses profit-based targeting. On that balanced sample the case still shows +108% ROI at a 10% success rate.
- Top SHAP drivers: `eqpdays` (handset age), `months` (tenure), `change_mou` (usage decline), `mou_momentum` (engineered).

## Final deliverables (`submissions/`)

- `MarioMarroquin.pdf` — 15-slide business deck (the main graded deliverable).
- `MarioMarroquin.ipynb` — self-contained notebook reproducing every number (executed end-to-end, 0 errors).
- `REFERENCES_OMNICAMPUS.txt` — reference list for the Omnicampus submission field.

## Repository structure

```
.
├── models/                 # final XGBoost (xgboost_final.json, portable) + model card
├── scripts/                # pipeline; common.py holds the shared split, loaders and bootstrap CIs
├── tests/                  # sanity checks on the pipeline outputs and on the numbers quoted in the deck
├── notebooks/              # final submission notebook (end-to-end, rendered)
├── outputs/
│   ├── figures/            # EDA + modeling charts
│   └── metrics/            # model comparison, lift, ROI (incl. prevalence stress test), SHAP tables
├── submissions/            # deck PDF, executed notebook, reference list
├── PLAN.md / RESEARCH.md / EXPERIMENTS.md / MARKET.md / PROPOSAL.md   # working documents
├── pyproject.toml          # dependencies (dev extras: pytest, pymupdf)
└── requirements-lock.txt   # versions used for the last full run (replace by `uv lock` -> uv.lock)
```

## Running it

```bash
uv sync                                   # or: pip install -r requirements-lock.txt
python scripts/run_all.py --with-eda      # eda -> features -> modeling -> ... -> slides
python scripts/run_all.py --from modeling # resume from a step; see the docstring for --with-optimize / --with-smote
python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute notebooks/final_assignment.ipynb --inplace
pytest -q                                 # needs the pipeline outputs under data/processed (not versioned)
```

Figures quoted in the deck and in the notebook text are read from `outputs/metrics/` by `scripts/deck_numbers.py`,
so a re-run updates the narrative; `tests/test_pipeline.py` checks that the PDF contains them.

> **Data note.** The dataset (`Client.csv`, `Record.csv`, ~100k customers × 100 columns) is provided by the GCI course under data-protection terms and is **not redistributed** here. Place it under `data/raw/` to reproduce.

## Author

**Mario Alejandro Marroquín** — GCI World 2026 September, University of Tokyo (Matsuo-Iwasawa Lab).
