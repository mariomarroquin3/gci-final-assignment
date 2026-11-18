"""Business insights behind the deck: who churns, where the money is, what to do per segment.
Entrada: data/processed/merged_raw.parquet, model_matrix.parquet (+ out-of-fold scores, built here)
Salida: outputs/metrics/insights_*.csv, outputs/figures/slides/ins_*.png

Rates are on the balanced sample (49.6% churn); relative differences are the finding, not the level.
Money figures use the same assumptions as roi_profit_targeting.py (40% margin, 12 months, offer costs
and success rates to be validated in the pilot) and a prior shift of the out-of-fold scores to a
realistic monthly churn.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from common import BASE, MET, PROC, SEED, XGB_PARAMS, load_model_matrix, load_raw

SLIDES = BASE / "outputs/figures/slides"
N_BASE, MARGIN, MONTHS = 100_000, 0.40, 12
BLUE, ORANGE, GREY, RED = "#1f77b4", "#d95f02", "#888888", "#c0392b"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

raw = load_raw()
base_rate = raw["churn"].mean()

# ---- out-of-fold scores for all 100k customers (every score comes from a model that never saw the customer) ----
oof_path = PROC / "oof_scores.parquet"
if not oof_path.exists():
    X, y = load_model_matrix()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p = cross_val_predict(XGBClassifier(**XGB_PARAMS), X, y, cv=cv, method="predict_proba")[:, 1]
    pd.DataFrame({"score": p}, index=X.index).to_parquet(oof_path)
oof = pd.read_parquet(oof_path)["score"]
ids = pd.read_parquet(PROC / "model_matrix.parquet", columns=["Customer_ID"])["Customer_ID"]
assert (ids.values == raw["Customer_ID"].values).all(), "model matrix rows do not match merged_raw"
raw["score"] = oof.values
raw["rev"] = raw["rev_Mean"].clip(lower=0)


def prior_shift(score, pi_sample, pi_real):
    s = score.clip(1e-6, 1 - 1e-6)
    odds = s / (1 - s) * (pi_real / (1 - pi_real)) / (pi_sample / (1 - pi_sample))
    return odds / (1 + odds)


# ============ 1. Renewal cliff: tenure window x device age ============
raw["tenure_band"] = pd.cut(raw["months"], [5, 10, 13, 23, 100], labels=["6-10", "11-13", "14-23", "24+"])
q = raw["eqpdays"].quantile([0.25, 0.5, 0.75]).values
dev_labels = [f"<= {q[0]:.0f}d", f"{q[0]:.0f}-{q[1]:.0f}d", f"{q[1]:.0f}-{q[2]:.0f}d", f"> {q[2]:.0f}d"]
raw["device_band"] = pd.cut(raw["eqpdays"], [-100, q[0], q[1], q[2], 1e5], labels=dev_labels)
heat = raw.groupby(["tenure_band", "device_band"], observed=True)["churn"].agg(["mean", "size"]).reset_index()
heat.columns = ["tenure_band", "device_band", "churn_rate", "n"]
heat.to_csv(MET / "insights_renewal_heatmap.csv", index=False)
mat = heat.pivot(index="tenure_band", columns="device_band", values="churn_rate")[dev_labels]
cnt = heat.pivot(index="tenure_band", columns="device_band", values="n")[dev_labels]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
im = ax.imshow(mat.values, cmap="OrRd", vmin=0.25, vmax=0.70)
ax.set_xticks(range(4)); ax.set_xticklabels(dev_labels); ax.set_yticks(range(4)); ax.set_yticklabels(mat.index)
ax.set_xlabel("Device age (quartiles of days with current handset)"); ax.set_ylabel("Months with the operator")
for i in range(4):
    for j in range(4):
        v, n = mat.values[i, j], cnt.values[i, j]
        ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.0%}\n(n={int(n):,})", ha="center", va="center",
                fontsize=8.5, color="white" if (not np.isnan(v) and v > 0.55) else "black")
ax.set_title("Churn rate by tenure and device age")
ax.spines[:].set_visible(False)
fig.tight_layout(); fig.savefig(SLIDES / "ins_renewal_heatmap.png"); plt.close(fig)

by_month = raw[raw["months"].between(6, 20)].groupby("months")["churn"].mean()
by_month.rename("churn_rate").to_csv(MET / "insights_churn_by_month.csv")

# ============ 2. Value at risk by risk quintile ============
raw["risk_q"] = pd.qcut(raw["score"], 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
var = raw.groupby("risk_q", observed=True).apply(lambda d: pd.Series({
    "pct_of_customers": len(d) / len(raw),
    "churn_rate": d["churn"].mean(),
    "mean_revenue": d["rev"].mean(),
    "share_of_revenue": d["rev"].sum() / raw["rev"].sum(),
    "share_of_churners": d["churn"].sum() / raw["churn"].sum(),
    "share_of_churned_revenue": (d["rev"] * d["churn"]).sum() / (raw["rev"] * raw["churn"]).sum()}), include_groups=False)
var.to_csv(MET / "insights_value_at_risk.csv")
rev_churn_rate = (raw["rev"] * raw["churn"]).sum() / raw["rev"].sum()
tier = pd.qcut(raw["rev"], 3, labels=["Low value", "Mid value", "High value"])
by_tier = raw.groupby(tier, observed=True).agg(mean_revenue=("rev", "mean"), churn_rate=("churn", "mean"), n=("churn", "size"))
by_tier.to_csv(MET / "insights_value_tiers.csv")
pd.Series({"customer_churn_rate": base_rate, "revenue_churn_rate": rev_churn_rate,
           "mean_rev_churners": raw.loc[raw.churn == 1, "rev"].mean(),
           "mean_rev_stayers": raw.loc[raw.churn == 0, "rev"].mean()}).to_csv(MET / "insights_revenue_churn.csv", header=["value"])

# ============ 3. Cost of doing nothing ============
rev_ch = raw.loc[raw.churn == 1, "rev"].mean()
rows = []
for pi in (0.02, 0.03, 0.061):
    lost = N_BASE * pi
    rows.append({"monthly_churn": pi, "customers_lost_per_month": round(lost), "revenue_leaving_per_month": round(lost * rev_ch),
                 "annualized_revenue_leaving": round(lost * rev_ch * 12), "margin_leaving_per_month": round(lost * rev_ch * MARGIN)})
pd.DataFrame(rows).to_csv(MET / "insights_cost_of_inaction.csv", index=False)

# ============ 4. Handset economics ============
bins = list(range(0, 901, 60)) + [5000]
raw["eq_bin"] = pd.cut(raw["eqpdays"], bins, right=False)
eq = raw.groupby("eq_bin", observed=True)["churn"].agg(["mean", "size"])
price_b = pd.cut(raw["hnd_price"], [0, 30, 100, 150, 600], labels=["<= $30", "$30-100", "$100-150", "> $150"])
price = raw.groupby(price_b, observed=True)["churn"].agg(["mean", "size"])
extra = {"refurbished": raw[raw["refurb_new"] == "R"]["churn"].mean(), "new": raw[raw["refurb_new"] == "N"]["churn"].mean(),
         "no_web_capability_data": raw[raw["hnd_webcap"].isna()]["churn"].mean(),
         "web_capable_mb": raw[raw["hnd_webcap"] == "WCMB"]["churn"].mean()}
hand = pd.concat([eq.assign(group="device_age_60d").rename_axis("segment").reset_index(),
                  price.assign(group="handset_price").rename_axis("segment").reset_index(),
                  pd.DataFrame({"segment": list(extra), "mean": list(extra.values()), "size": [np.nan] * len(extra),
                                "group": "handset_type"})])
hand["segment"] = hand["segment"].astype(str)
hand.rename(columns={"mean": "churn_rate", "size": "n"}).to_csv(MET / "insights_handset.csv", index=False)
cross = eq["mean"].values
first_above = next((i for i in range(len(cross)) if (cross[i:] > base_rate).all()), None)
pd.Series({"eqpdays_threshold_above_base": 60 * first_above if first_above is not None else np.nan,
           "base_rate": base_rate}).to_csv(MET / "insights_device_threshold.csv", header=["value"])

fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
ax[0].plot([b.left for b in eq.index], eq["mean"] * 100, marker="o", ms=3.5, color=ORANGE)
ax[0].axhline(base_rate * 100, color=GREY, ls="--", lw=1, label=f"sample average {base_rate:.0%}")
ax[0].set_xlabel("Days with current handset"); ax[0].set_ylabel("Churn rate (%)")
ax[0].set_title("Risk rises with handset age"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].bar(price.index.astype(str), price["mean"] * 100, color=BLUE)
ax[1].axhline(base_rate * 100, color=GREY, ls="--", lw=1)
for i, v in enumerate(price["mean"] * 100):
    ax[1].text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=8.5)
ax[1].set_ylim(30, 65); ax[1].set_ylabel("Churn rate (%)"); ax[1].set_title("Cheaper handsets churn more")
fig.tight_layout(); fig.savefig(SLIDES / "ins_handset.png"); plt.close(fig)

# ============ 5. Drivers vs non-drivers (read from segment_signals.csv) ============
seg = pd.read_csv(MET / "segment_signals.csv")
pick = [("Handset > 530d, tenure 24+", seg[(seg.signal == "device_age_tenure24+") & seg.segment.str.startswith("oldest")]),
        ("Months 11-13 (renewal window)", seg[(seg.signal == "tenure_window") & (seg.segment == "months 11-13")]),
        ("Usage < 10 min/month", seg[(seg.signal == "usage") & (seg.segment == "mou_Mean < 10")]),
        ("Newest handsets, tenure 24+", seg[(seg.signal == "device_age_tenure24+") & seg.segment.str.startswith("newest")]),
        ("Months 6-10", seg[(seg.signal == "tenure_window") & (seg.segment == "months 6-10")])]
drv = [(lbl, d.churn_rate.iloc[0]) for lbl, d in pick]
non = [("Dropped/blocked calls: worst quartile", seg[seg.signal == "drop_blk_quartile"].churn_rate.iloc[-1]),
       ("Dropped/blocked calls: best quartile", seg[seg.signal == "drop_blk_quartile"].churn_rate.iloc[0]),
       ("Overage charges", seg[(seg.signal == "overage") & (seg.segment == "ovrrev_Mean > 0")].churn_rate.iloc[0]),
       ("Customer-care calls", seg[(seg.signal == "care_calls") & (seg.segment == "custcare_Mean > 0")].churn_rate.iloc[0]),
       ("Top revenue quartile", seg[seg.signal == "rev_quartile"].churn_rate.iloc[-1])]
labels = [a for a, _ in drv + non]
vals = [b * 100 for _, b in drv + non]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
colors = [ORANGE] * len(drv) + [GREY] * len(non)
ypos = list(range(len(labels)))[::-1]
ax.barh(ypos, vals, color=colors)
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=9)
ax.axvline(base_rate * 100, color="black", ls="--", lw=1)
ax.text(base_rate * 100 + 0.5, len(labels) - 0.4, f"average {base_rate:.0%}", fontsize=8)
for y_, v in zip(ypos, vals):
    ax.text(v + 0.6, y_, f"{v:.0f}%", va="center", fontsize=8.5)
ax.set_xlim(0, 75); ax.set_xlabel("Churn rate (%)")
ax.set_title("What separates churners (orange) vs what does not (grey)")
fig.tight_layout(); fig.savefig(SLIDES / "ins_drivers_vs_not.png"); plt.close(fig)

# ============ 6. Profile: region, household, credit ============
prof = []
for col in ["area", "uniqsubs", "asl_flag", "creditcd", "refurb_new"]:
    g = raw.groupby(col, observed=True)["churn"].agg(["mean", "size"]).reset_index()
    g.columns = ["segment", "churn_rate", "n"]
    g.insert(0, "group", col)
    prof.append(g[g["n"] >= 2000])
pd.concat(prof).assign(segment=lambda d: d["segment"].astype(str)).to_csv(MET / "insights_profile.csv", index=False)

# ============ 7. Playbook: mutually exclusive segments, offer, expected value ============
OFFERS = {"Renewal credit": (15.0, 3.0, 0.15), "Device Refresh": (40.0, 5.0, 0.20),
          "Reactivation credit": (15.0, 3.0, 0.15), "Loyalty credit (EP>0 only)": (15.0, 3.0, 0.15)}
seg_of = np.where(raw["months"].between(11, 13), "Renewal window (months 11-13)",
          np.where(raw["mou_Mean"] < 10, "Near-zero usage",
          np.where(raw["eqpdays"] > 540, "Aged handset (> 540d)", "Rest of base")))
raw["segment"] = seg_of
offer_of = {"Renewal window (months 11-13)": "Renewal credit", "Aged handset (> 540d)": "Device Refresh",
            "Near-zero usage": "Reactivation credit", "Rest of base": "Loyalty credit (EP>0 only)"}
scale = N_BASE / len(raw)
play = []
for name, d in raw.groupby("segment"):
    row = {"segment": name, "offer": offer_of.get(name, "-"), "pct_of_base": len(d) / len(raw),
           "churn_rate_sample": d["churn"].mean(), "mean_revenue": d["rev"].mean()}
    for pi in (0.061, 0.03):
        p = prior_shift(d["score"], base_rate, pi)
        row[f"churn_adj_{pi:.1%}"] = p.mean()
        if name in offer_of:
            c_off, c_con, s = OFFERS[offer_of[name]]
            ep = s * p * d["rev"] * MARGIN * MONTHS - (s * c_off + c_con)
            sel = ep > 0
            cost = (s * c_off + c_con) * sel.sum()
            row[f"contacted_pct_of_segment_{pi:.1%}"] = sel.mean()
            row[f"net_per_30d_{pi:.1%}"] = ep[sel].sum() * scale
            row[f"roi_pct_{pi:.1%}"] = 100 * ep[sel].sum() / cost if cost else np.nan
    play.append(row)
play = pd.DataFrame(play).sort_values("pct_of_base", ascending=False)
play.to_csv(MET / "insights_playbook.csv", index=False)

# Break-even monthly revenue: the customer must pay at least this much for the offer to have EP > 0
be = []
for pi in (0.061, 0.03):
    for name, (c_off, c_con, s_) in OFFERS.items():
        for label, p_ in (("segment-average churn", play.loc[play.offer == name, f"churn_adj_{pi:.1%}"].mean()),
                          ("top-quintile churn", prior_shift(raw.loc[raw.risk_q == "Q5 highest", "score"], base_rate, pi).mean())):
            be.append({"prevalence": pi, "offer": name, "churn_assumed": label, "p": round(p_, 3),
                       "breakeven_monthly_revenue": round((s_ * c_off + c_con) / (s_ * p_ * MARGIN * MONTHS), 1)})
pd.DataFrame(be).to_csv(MET / "insights_breakeven.csv", index=False)
print(pd.DataFrame(be).to_string(index=False))

print(heat.pivot(index="tenure_band", columns="device_band", values="churn_rate").round(3).to_string())
print(var.round(3).to_string()); print(by_tier.round(3).to_string())
print(pd.read_csv(MET / "insights_revenue_churn.csv").to_string(index=False))
print(pd.read_csv(MET / "insights_cost_of_inaction.csv").to_string(index=False))
print(pd.read_csv(MET / "insights_device_threshold.csv").to_string(index=False))
print(play.round(3).T.to_string())
