# PROPOSAL — Business case for Company A (post-audit revision)

> Written 2026-10-31 after the prevalence audit (EXPERIMENTS #5–#7). Numbers come from
> `outputs/metrics/*.csv`; every offer cost, uplift and acceptance rate is an **assumption to be measured in the pilot**.

## 1. What changed and why it matters

The previously submitted deck headlined **+$310k net / 239% ROI** for targeting the top 10% of customers.
That figure came from `roi_model.py`, which had an index-alignment bug (see §1b), and it also treated the dataset's **49.6% churn rate as the real
churn rate of Company A**. Company A's own data is a balanced sample (the course notes call it
"inusualmente balanceado"), while operators typically lose 2–6% of subscribers per month
(América Móvil Q2-2025: 6.1% Central America, 3.0% Mexico; see `MARKET.md`).

The model's ranking ability (TPR/FPR) does not depend on prevalence, but its **precision does**.
Reweighting (`roi_prevalence.py`), 100k customers, 20% offer success, $40 offer:

| Assumed monthly churn | Top-10% precision | Net impact | ROI |
|---|---|---|---|
| 49.6% (sample as-is) | 79.9% | +$258k | 198% |
| 6.1% | 20.8% | −$14k | −22% |
| 3.0% | 11.1% | −$33k | −58% |
| 2.0% | 7.6% | −$39k | −71% |

Uncertainty (bootstrap over the 30k test customers, 300 draws; `roi_prevalence_ci.csv`): the 95% interval
of the top-10% net impact is $245k to $272k on the sample as-is and −$18k to −$10k at 6.1% churn, so the loss
at realistic churn is not noise. Capping revenue at its 99th percentile ($228) moves the point estimates by
less than 1–2%, so the heavy revenue tail is not what drives the result.

**Conclusion:** "contact the top decile with a $40 device offer" only pays if churn is very high. The
proposal must be reframed from *a fixed-depth campaign* to *value-based targeting with a measured pilot*.
This is also a stronger story: it is exactly what Ascarza (2018) and Lemmens & Gupta recommend.

## 2. Revised proposal: a three-layer retention engine

**Layer 1 — Score and rank (what the PoC proves).** XGBoost churn score (test AUC 0.698, 95% CI 0.692–0.703;
5-fold CV on train 0.696; tuned blend 0.6997, inside the CI; ~0.70 is the dataset's signal ceiling). At the 0.5 threshold the model
misses 36% of churners, so it is a ranking tool, not a verdict. The 85–90% accuracies reported in some papers do not transfer:
reproducing the SMOTE-before-split setup gives accuracy 0.94 / AUC 0.97 on the *same data* where the
honest AUC is 0.67 (EXPERIMENTS #5).

**Layer 2 — Contact only when expected profit is positive.**
`EP_i = Δp_i × V_i − (acceptance × offer_cost + contact_cost)`, with `Δp_i = P(retained | offer) − P(retained | no offer)`
assumed = `uplift × p_i` (the offer keeps a share *uplift* of would-be churners; credits 15%, handset 20%). *Acceptance*
(credits 30%, handset 20%) is the share of contacted customers who take the offer: we pay for every taker, churner or not,
so acceptance ≥ uplift. An earlier version used one "success rate" for both, which understated the cost. `p_i` is the prevalence-adjusted
churn probability and `V_i = revenue × 40% margin × 12 months`. At 100k customers (`roi_profit_targeting.py`):

| Churn | Offer | Contacted | Expected retained | Net impact | ROI |
|---|---|---|---|---|---|
| 6.1% | Device Refresh ($40; uplift 20%, acceptance 20%) | 2.5% of base | 65 | $15k | 48% |
| 6.1% | Loyalty credit ($15; uplift 15%, acceptance 30%) | 4.7% | 89 | $19k | 55% |
| 3.0% | Device Refresh | 0.3% | 5 | $2k | 36% |
| 3.0% | Loyalty credit | 0.7% | 8 | $2k | 46% |

Per 30-day window. Annualised at 6.1% churn that is roughly $0.2–0.4M for a 100k base — real, but a fraction of the
old headline.

**Correction (2026-11-19).** Earlier versions summed the balanced sample as if it were the real base, which
over-represents churners and overstated these totals by ~35–40% (for example $55k instead of $35k). Every total now
weights churners by π/π_s and stayers by (1−π)/(1−π_s) (`common.population_weights`); the weighted average of the
re-scaled probabilities then matches the target churn (6.03% vs 6.1%).

### 1b. Bug found during the audit

`modeling.py` saved `test_scored.parquet` with `index=False`, and `roi_model.py` then looked up each
customer's `rev_Mean` and `eqpdays` with `raw.loc[scored.index]`. The index was 0..29,999, not the test
customers' ids, so revenue and the ">400 days" Device Refresh filter were attached to the wrong
customers. Fixed: `modeling.py` now saves the index and the ROI scripts restore it with the same
split (asserting the labels match). Corrected values: top-10% campaign $250k / 192% (was $310.5k /
239%); Device-Refresh-only scope $73k / 144% (was $149.9k / 188%). The notebook, which aligned
correctly, already showed $250k / 192%.

**Layer 3 — Match the offer to the driver (from the EDA/SHAP).**

| Segment (sample churn) | Driver | Offer |
|---|---|---|
| Handset > 540 days (≈ 55.8% vs 42.7% when newer and outside the renewal window) | Equipment age (#1 SHAP feature) | Financed upgrade + trade-in |
| Tenure 11–13 months (65% / 62% / 55%, vs 29–40% at months 6–10) | Looks like contract-end behaviour (hypothesis) | Renewal-window offer 30 days before month 11 |
| Near-zero usage (< 10 min/month, 65%, ~3.8% of base) | Disengagement | Low-cost reactivation (credit / bundle), not a handset |
| Network quality (drops/blocks), overage, care calls | **No separation** (churn 47–53% across quartiles) | Do not build the proposal on network fixes |

The last row is a finding worth showing: the intuitive story ("bad network → churn") is not in this data.

### Insights behind the playbook (`scripts/insights.py`, outputs in `outputs/metrics/insights_*.csv`)

1. **Two mechanisms inside "device age".** Months 11–13 (19.7% of the base) churn at 61%, and still 58% with the
   newest handsets: a contract-end effect (hypothesis), not a device problem. Among customers with 24+ months,
   churn rises from 34.1% (newest handsets) to 57.1% (oldest): the device-age mechanism. Two levers, two offers.
2. **Churn is value-neutral.** Churners pay $58 on average vs $59 for stayers; churn is 51% in the low-revenue
   tier vs 49% in the high tier, which pays 3.8× more. Rank by expected profit, not by risk alone.
3. **Break-even revenue (6.1% monthly churn).** A $15 renewal credit pays for customers paying ≥ $81/month
   ($50 if top-risk quintile); a $40 device offer needs ≥ $182/month ($92 top-risk). Handset subsidies are a
   premium-tier tool; renewal and reactivation credits are the volume lever.
4. **Cost of doing nothing (per 100k customers).** At 6.1% monthly churn, 6,100 customers and $355k of
   monthly revenue leave each month ($4.3M over the next 12 months); at 3.0%, 3,000 customers and $175k.
5. **Handset signals.** Churn passes the average at ~300 days of handset age (coinciding with the first renewal
   window); phones up to $30 churn 57% vs 41% above $150; refurbished 53% vs 49% new.
6. **Where churn comes from and segment playbook** (mutually exclusive, weighted to 100k real customers, offer
   costs and success rates are assumptions). Share of churners: renewal window 24%, aged handset 25%, near-zero usage
   4%, usage falling on a handset > 300 days 5%, overage on a handset > 300 days 9% (the last two from a depth-3 tree on
   the remaining customers); **33% show no mechanism**. Net per 30 days at 6.1% churn: renewal +$7k, near-zero +$0.4k,
   aged handset +$2k, usage falling +$0.5k, overage (plan right-sizing) +$3k, no mechanism (EP > 0 only) +$5k; total
   about +$19k (+$2k at 3.0%).
7. **How much churn it removes.** With today's assumptions (uplift 15% credits / 20% handset; acceptance 30% / 20%)
   the playbook contacts ~4,100 and keeps ~81 customers a month per 100k: churn 6.10% → 6.02% (−1.3% relative; −0.3% at
   3.0% churn), at ~$402 per customer kept. A 5% cut needs an uplift of ~26% and a 10% cut ~36%: that is the pilot's target.
8. **The unexplained third** looks like stayers (newer handsets, stable or rising usage, 25% in their first year), so
   no model can flag it with these data. Request exit reasons, porting requests, contract end dates and monthly
   payment/usage history.

9. **A 10-variable scorecard is enough.** The 10 strongest variables (handset age, tenure, usage trend, plan fee,
   bill and handset price) reach AUC 0.683 vs 0.698 with all 234 and almost the same top-decile precision (78.2% vs
   79.4%); the same 10 are selected in every CV fold. Contract-cycle features add nothing (−0.0003) and there is
   no second cliff at months 23–25 (48–52%), so the renewal cliff is a one-time event (`scripts/parsimony_cv.py`).

The out-of-fold scores used for the segment tables come from a 5-fold model, so every score was produced by a
model that had not seen that customer.

## 2b. Monitoring in production (MLOps)

`scripts/monitoring.py` writes the plan (`outputs/metrics/monitoring_plan.csv`) and a drift drill
(`monitoring_drift.csv`): treating the newest 30% of customer IDs as a "new month", the PSI check flags major drift in
tenure, handset age, plan fee, handset price and the score itself (PSI 0.33), while the AUC on that cohort held at 0.720.
Data drift and performance are therefore monitored separately.

| Component | What is measured (monthly) | Alert → action |
|---|---|---|
| Data drift | PSI of the 10 scorecard variables and of the score vs training data | PSI > 0.25 → investigate; retrain if it persists 2 months |
| Concept drift | AUC and precision@10% on the control group once churn is observed (31–60 days later) | AUC < 0.67 → retrain on the latest labelled months |
| Model performance | Champion vs challenger on the same labelled month | +0.01 AUC for 2 months → promote the challenger |
| Calibration drift | Brier and calibration error vs observed churn in the control group | error > 3% → re-estimate the prior shift, recalibrate |
| Business performance | Uplift (offer vs control churn), acceptance, cost per customer kept, ROI per offer | ROI < 0 or no significant uplift for 2 months → stop the offer |
| Pipeline monitoring | Row counts, schema, nulls, score distribution, job status | rows ±5%, new nulls or failed job → block the run |
| Model versioning | Model, data snapshot and code version (git commit + requirements-lock) on every score | score without a version → reject the batch |

## 3. Pilot (the contract-winning next step)

Observational data cannot tell who *responds* to an offer (Ascarza 2018). Phase 2 is a randomised pilot:

- Scored base → eligible set (EP > 0) → random split into **offer** vs **holdout** (no contact).
- **Sample size** (two-sided α = 0.05, power 80%, target-group churn ≈ 18%): detecting a 4-point absolute
  reduction needs ~1,450 customers per arm; a 2-point reduction needs ~5,800 per arm.
- Measures: (a) **real churn prevalence** and precision in the scored base, (b) offer acceptance and
  *uplift*, (c) cost per retained customer. Decision rule: scale only the offers whose measured ROI > 0.
- Timeline: 4 weeks scoring/integration, 8 weeks run (covers one 30–60 day churn window), 2 weeks readout.

## 4. Risks and open questions

1. **Prevalence unknown** — the single largest uncertainty; ask Company A for the true monthly churn and
   the sampling procedure of the 100k records. Until then show both scenarios.
2. **Model calibration under prior shift** — the odds-ratio adjustment assumes the score is calibrated on
   the sample (Brier 0.2197); re-check on the pilot base.
3. **Currency / market mismatch** — dataset ARPU is ~$58/month while the market anchor in `MARKET.md` is
   El Salvador (mostly prepaid). Verify the regional ARPU before claiming local dollars.
4. **Offer economics are assumptions** (cost, success, 12-month horizon, 40% margin); show a sensitivity
   table instead of a single point.
5. **Selection bias in EP ranking** — choosing customers with the highest estimated EP over-selects
   estimation noise; the holdout in the pilot is the correction.

## 5. What to change in the deck (before 2026-11-28)

1. ROI slide (done): replace the single $310k/239% headline with the two-scenario view (sample as-is vs 3–6%
   churn) and the profit-targeting table. State the assumption explicitly.
2. Model slide: add one line/footnote — SMOTE-before-split inflates the same data to AUC 0.97.
3. Proposal slide: present the three layers and the segment-offer matrix; drop "fixed top-10% campaign".
4. Keep the A/B pilot slide and add the sample-size numbers.
5. Re-export the PDF (≤ 15 slides, ≤ 10 MB) and re-upload notebook + references together.
