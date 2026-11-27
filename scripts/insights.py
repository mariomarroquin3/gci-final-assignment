"""Business insights behind the deck: who churns, where the money is, what to do per segment.
Entrada: data/processed/merged_raw.parquet, model_matrix.parquet (+ out-of-fold scores, built here)
Salida: outputs/metrics/insights_*.csv, outputs/figures/slides/ins_*.png

Rates are on the balanced sample (49.6% churn); relative differences are the finding, not the level.
Money figures use the same assumptions as roi_profit_targeting.py (40% margin, 12 months, offer costs
and success rates to be validated in the pilot) and a prior shift of the out-of-fold scores to a
realistic monthly churn.

Caveat: segment definitions (months 11-13, handset > 540d, depth-3 tree on the remainder) are chosen on the same
100k customers they are reported on, so the "67% explained" and net-impact figures are optimistic. The pilot (or
defining the segments on one fold and reporting on another) is the clean check.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from common import (BASE, MET, OFFER_TERMS, PROC, SEED, XGB_PARAMS, expected_profit, load_model_matrix, load_raw,
                    population_weights, prior_shift)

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

# ============ 7. Where churn comes from + playbook: mutually exclusive segments ============
# Segments are checked in this order. The two "mid-age handset" groups come from a depth-3 decision tree fitted
# on the customers left after the first three rules (EXPERIMENTS.md #14); thresholds are rounded.
raw["mou_trend"] = raw["mou_Mean"] / (raw["avg6mou"] + 1)
mid_age = raw["eqpdays"] > 300
rules = [
    ("Renewal window (months 11-13)", raw["months"].between(11, 13), "Renewal credit"),
    ("Near-zero usage", raw["mou_Mean"] < 10, "Reactivation credit"),
    ("Aged handset (> 540d)", raw["eqpdays"] > 540, "Device Refresh"),
    ("Usage falling, handset > 300d", mid_age & (raw["mou_trend"] < 0.8), "Reactivation credit"),
    ("Paying overage, handset > 300d", mid_age & (raw["ovrrev_Mean"] > 2), "Plan right-sizing"),
]
raw["segment"] = "No clear mechanism"
assigned = pd.Series(False, index=raw.index)
for name, mask, _ in rules:
    m = mask.fillna(False) & ~assigned
    raw.loc[m, "segment"] = name
    assigned |= m
offer_of = {name: offer for name, _, offer in rules}
offer_of["No clear mechanism"] = "Loyalty credit (EP>0 only)"
SEG_ORDER = [r[0] for r in rules] + ["No clear mechanism"]
OFFERS = {"Renewal credit": OFFER_TERMS["credit"], "Device Refresh": OFFER_TERMS["device"],
          "Reactivation credit": OFFER_TERMS["credit"], "Plan right-sizing": OFFER_TERMS["credit"],
          "Loyalty credit (EP>0 only)": OFFER_TERMS["credit"]}

W = {pi: population_weights(raw["churn"], pi) for pi in (0.061, 0.03)}   # sample -> 100k real customers
P = {pi: prior_shift(raw["score"].values, base_rate, pi) for pi in (0.061, 0.03)}
assert all(abs((W[pi] * P[pi]).sum() / N_BASE - pi) < 0.005 for pi in W), "weighted churn must match prevalence"


def run_playbook(pi, uplift_scale=1.0):
    """Contact a customer iff EP > 0 under its segment's offer; return per-segment totals for 100k customers."""
    w, p = W[pi], P[pi]
    rows = []
    for name in SEG_ORDER:
        m = (raw["segment"] == name).values
        ep, dp, exp_cost = expected_profit(p[m], raw["rev"].values[m], OFFERS[offer_of[name]], uplift_scale)
        ep = np.nan_to_num(ep, nan=-1.0)
        sel = ep > 0
        wm = w[m]
        cost = (exp_cost * wm[sel]).sum()
        rows.append({"segment": name, "offer": offer_of[name],
                     "pct_of_base": wm.sum() / N_BASE, "pct_of_churners": raw["churn"].values[m].sum() / raw["churn"].sum(),
                     "churn_rate_sample": raw["churn"].values[m].mean(), "mean_revenue": np.nanmean(raw["rev"].values[m]),
                     f"churn_adj_{pi:.1%}": (wm * p[m]).sum() / wm.sum(),
                     f"contacted_{pi:.1%}": wm[sel].sum(), f"contacted_pct_of_segment_{pi:.1%}": wm[sel].sum() / wm.sum(),
                     f"retained_{pi:.1%}": (wm * dp)[sel].sum(),
                     f"net_per_30d_{pi:.1%}": (wm * ep)[sel].sum(), f"cost_{pi:.1%}": cost,
                     f"roi_pct_{pi:.1%}": 100 * (wm * ep)[sel].sum() / cost if cost else np.nan})
    return pd.DataFrame(rows)


p61, p30 = run_playbook(0.061), run_playbook(0.03)
play = p61.merge(p30[["segment"] + [c for c in p30.columns if c.endswith("3.0%")]], on="segment")
play.to_csv(MET / "insights_playbook.csv", index=False)
play[["segment", "pct_of_base", "pct_of_churners", "churn_rate_sample", "churn_adj_6.1%"]].to_csv(
    MET / "insights_churn_sources.csv", index=False)

# Effect on churn: how much of the monthly churn the playbook removes, per 100k customers
eff = []
for pi in (0.061, 0.03):
    t = play
    churners = N_BASE * pi
    retained = t[f"retained_{pi:.1%}"].sum()
    cost = t[f"cost_{pi:.1%}"].sum()
    eff.append({"monthly_churn": pi, "churners_per_month": churners, "contacted": t[f"contacted_{pi:.1%}"].sum(),
                "retained": retained, "churn_after": (churners - retained) / N_BASE,
                "reduction_pp": 100 * retained / N_BASE, "reduction_relative": retained / churners,
                "net_per_30d": t[f"net_per_30d_{pi:.1%}"].sum(), "cost": cost,
                "cost_per_retained": cost / retained if retained else np.nan})
pd.DataFrame(eff).to_csv(MET / "insights_effect.csv", index=False)

# How the effect depends on the (unknown) uplift of the offers
curve = []
for k in np.arange(0.25, 3.01, 0.125):
    t = run_playbook(0.061, uplift_scale=k)
    curve.append({"uplift_scale": k, "credit_uplift": OFFER_TERMS["credit"][3] * k, "retained": t["retained_6.1%"].sum(),
                  "reduction_relative": t["retained_6.1%"].sum() / (N_BASE * 0.061),
                  "net_per_30d": t["net_per_30d_6.1%"].sum(), "contacted": t["contacted_6.1%"].sum()})
curve = pd.DataFrame(curve)
curve.to_csv(MET / "insights_effect_curve.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.0))
ax[0].plot(curve["credit_uplift"] * 100, curve["reduction_relative"] * 100, color=ORANGE, marker="o", ms=3)
ax[0].axvline(15, color=GREY, ls="--", lw=1)
ax[0].text(15.5, ax[0].get_ylim()[1] * 0.92, "assumed today\n(uplift 15% credits, 20% device)", fontsize=8)
ax[0].set_xlabel("Offer uplift: share of would-be churners kept (credits)")
ax[0].set_ylabel("Monthly churn removed (%, relative)")
ax[0].set_title("How much churn the playbook removes"); ax[0].grid(alpha=.3)
ax[1].plot(curve["credit_uplift"] * 100, curve["net_per_30d"] / 1e3, color=BLUE, marker="o", ms=3)
ax[1].axvline(15, color=GREY, ls="--", lw=1)
ax[1].set_xlabel("Offer uplift (credits)"); ax[1].set_ylabel("Net value, USD thousands / 30 days")
ax[1].set_title("…and what it is worth (100k customers, 6.1% churn)"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(SLIDES / "ins_effect_curve.png"); plt.close(fig)

# Where churn comes from (figure)
src = play.set_index("segment").loc[SEG_ORDER]
fig, ax = plt.subplots(figsize=(9.0, 4.4))
yy = np.arange(len(src))[::-1]
ax.barh(yy + 0.18, src["pct_of_churners"] * 100, height=0.36, color=[ORANGE] * 5 + [GREY], label="share of churners")
ax.barh(yy - 0.18, src["pct_of_base"] * 100, height=0.36, color="#c9d6e8", label="share of customers (real base)")
for y_, v, r in zip(yy, src["pct_of_churners"] * 100, src["churn_rate_sample"] * 100):
    ax.text(v + 0.6, y_ + 0.18, f"{v:.0f}% of churners · churn {r:.0f}%", va="center", fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels(src.index, fontsize=9)
ax.set_xlim(0, 75); ax.set_xlabel("%"); ax.legend(fontsize=8, loc="lower right")
ax.set_title("Where churn comes from: five mechanisms and what is still unexplained")
fig.tight_layout(); fig.savefig(SLIDES / "ins_churn_sources.png"); plt.close(fig)

# Break-even monthly revenue: the customer must pay at least this much for the offer to have EP > 0
be = []
q5 = (raw["risk_q"] == "Q5 highest").values
for pi in (0.061, 0.03):
    w, p = W[pi], P[pi]
    for name, (c_off, c_con, acc_, s_) in OFFERS.items():
        segs = [k for k, v in offer_of.items() if v == name]
        m = raw["segment"].isin(segs).values
        for label, p_ in (("segment-average churn", (w[m] * p[m]).sum() / w[m].sum()),
                          ("top-quintile churn", (w[q5] * p[q5]).sum() / w[q5].sum())):
            be.append({"prevalence": pi, "offer": name, "churn_assumed": label, "p": round(p_, 3),
                       "breakeven_monthly_revenue": round((acc_ * c_off + c_con) / (s_ * p_ * MARGIN * MONTHS), 1)})
pd.DataFrame(be).to_csv(MET / "insights_breakeven.csv", index=False)
print(pd.DataFrame(be).to_string(index=False))
print(pd.DataFrame(eff).round(4).to_string(index=False))

print(heat.pivot(index="tenure_band", columns="device_band", values="churn_rate").round(3).to_string())
print(var.round(3).to_string()); print(by_tier.round(3).to_string())
print(pd.read_csv(MET / "insights_revenue_churn.csv").to_string(index=False))
print(pd.read_csv(MET / "insights_cost_of_inaction.csv").to_string(index=False))
print(pd.read_csv(MET / "insights_device_threshold.csv").to_string(index=False))
print(play.round(3).T.to_string())
