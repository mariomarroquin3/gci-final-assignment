# GCI Final Assignment — Telecom Churn: From Prediction to a Retention Playbook

Final capstone project for **GCI (Global Consumer Intelligence) World 2026**, Data Science & AI program of the Matsuo-Iwasawa Laboratory, The University of Tokyo.

**Brief.** Acting as an associate on a proof-of-concept (PoC) engagement for an anonymous wireless operator ("Company A", ~100k subscribers), turn raw usage, billing and account data into a **business proposal with quantified impact** — not just a model.

**Proposal.** A retention engine: score every customer with XGBoost, contact only those with a positive expected profit, and match the offer to the reason they are likely to leave (renewal window, aged handset, falling usage, overage). Five mechanisms explain 67% of churners. With today's assumed uplift and acceptance the playbook keeps ~81 customers a month per 100k (−1.3% of churn, +$19k net per 30 days at 6.1% monthly churn); a 90-day randomized pilot measures the real uplift before scaling, and a monitoring plan (drift, calibration, ROI, versioning) runs from day one.

## Key results

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (most-frequent) | 0.504 | 0.500 | — | — | — |
| Logistic Regression (clipped + log inputs) | 0.608 | 0.649 | 0.608 | 0.586 | 0.597 |
| Random Forest | 0.625 | 0.678 | 0.617 | 0.642 | 0.630 |
| **XGBoost (chosen, in `models/`)** | **0.638** | **0.698** | **0.632** | **0.644** | **0.638** |
| LightGBM | 0.640 | 0.697 | 0.633 | 0.653 | 0.643 |

Test set (30%, seed 42); model chosen by 5-fold CV on the training set (XGBoost 0.696). Source: `outputs/metrics/model_comparison.csv`.

- The target is near 50/50 and per-customer signal is weak → the model is used as a **ranking tool**: in the top 10%, precision is ~80% on the balanced sample (recall 16%, lift 1.6×) and 17% in a real base with 6.1% churn (recall 27%, lift 2.7×). Out-of-cohort test (oldest 70% of customer IDs → newest 30%): AUC 0.720. Calibration: Brier 0.220, calibration error 1.1%.
- **Economics** (`outputs/metrics/insights_effect.csv`, `roi_prevalence.txt`): a fixed top-10% campaign shows **~$258k / 198% ROI on the balanced sample** but loses money at realistic 2–6% churn; targeting by expected profit, with totals weighted to the real base, yields **~$19k net per 30 days per 100k customers** at 6.1% churn. Data quality is audited in `DATA_REPORT.md`; the math is in `docs/matematica/`.
- Top SHAP drivers: `eqpdays` (handset age), `months` (tenure), `change_mou` (usage decline), `mou_momentum` (engineered).

## Which ROI number to use

Three figures appear in the outputs, each for a different case: **~$258k** (`roi_prevalence.txt`, top-10% on the *balanced sample*, 49.6% churn, not realistic), **$77k** (`roi_summary.txt`, legacy `roi_model.py`, same balanced sample) and **~$19k net per 30 days per 100k at 6.1% churn** (`insights_effect.csv`, weighted to the real base). **Only the last one is the headline.**

## Limitations

- Segment thresholds (renewal window, handset age, tree on the remainder) are chosen on the same customers they are reported on, so segment shares and net impact are optimistic until the pilot confirms them.
- Value per retained customer = 12 months of 40% margin, with no discounting or later churn; 40% is an EBITDA-type margin, not an incremental contribution margin. Expected profit is EP = Δp·V − (acceptance·cost + contact), with Δp = uplift × churn probability; uplift (15% credits, 20% handset) and acceptance (30% / 20%) are assumptions the pilot measures.
- Imputation medians and one-hot encoding are computed before the split (unsupervised; effect on AUC ≈ 0.0002).
- Tests that need `data/processed` are skipped without the data; `tests/test_artifacts.py` checks the versioned outputs.

## Final deliverables (`submissions/`)

- `MarioMarroquin.pdf` — 15-slide business deck: why customers leave, what to do, how much it changes and how to run it.
- `MarioMarroquin.zip` — notebook submission: the executed notebook plus the scripts, metrics and model it reads (see `HOW_TO_RUN.txt`; data not included).
- `MarioMarroquin.ipynb` — the same notebook, executed end to end with 0 errors. It also runs **on its own**: put it next to `Client.csv` and `Record.csv` (or `Record (1).csv`); the tables from the longer scripts are embedded and written to `outputs/metrics/` when missing. Upload this file if the portal takes a single notebook.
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
python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute notebooks/final_assignment.ipynb --inplace && python scripts/clean_notebook.py
pytest -q                                 # needs the pipeline outputs under data/processed (not versioned)
```

Figures quoted in the deck and in the notebook text are read from `outputs/metrics/` by `scripts/deck_numbers.py`,
so a re-run updates the narrative; `tests/test_pipeline.py` checks that the PDF contains them.

> **Data note.** The dataset (`Client.csv`, `Record.csv`, ~100k customers × 100 columns) is provided by the GCI course under data-protection terms and is **not redistributed** here. Place it under `data/raw/` to reproduce.

## Author

**Mario Alejandro Marroquín** — GCI World 2026 September, University of Tokyo (Matsuo-Iwasawa Lab).
