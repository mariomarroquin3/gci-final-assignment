"""Every number quoted in the deck / notebook text, read from outputs/metrics/*.

build_slides.py and build_notebook.py import `N` from here instead of typing figures by hand, so a
re-run of the pipeline updates the narrative too. tests/test_deck_numbers.py checks that the PDF
contains these values.
"""
import json
import math
import re

import pandas as pd

from common import MET, MODELS, plain

BENCHMARK_AUC = 0.691  # public solution for this dataset (diegoarz02/GCI-Final-Telecom-Churn), external


def usd(v, k=True):
    """-17540 -> '−$18k'; 249800 -> '$250k'."""
    sign = "−" if v < 0 else ""
    v = abs(v)
    if k and v < 1000:
        return f"{sign}${v / 1000:.1f}k"
    return f"{sign}${v / 1000:,.0f}k" if k else f"{sign}${v:,.0f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def n_per_arm(p_bar, delta, z_alpha=1.96, z_power=0.84):
    """Two-sided alpha 0.05, power 80%: customers per arm to detect an absolute churn reduction `delta`."""
    return math.ceil(2 * (z_alpha + z_power) ** 2 * p_bar * (1 - p_bar) / delta ** 2)


def _load():
    comp = pd.read_csv(MET / "model_comparison.csv").set_index("model")
    lift = pd.read_csv(MET / "lift_by_decile.csv")
    ci = json.loads((MET / "best_model_ci.json").read_text())
    shap = pd.read_csv(MET / "shap_top20.csv")
    prev = pd.read_csv(MET / "roi_prevalence.csv")
    prev_ci = pd.read_csv(MET / "roi_prevalence_ci.csv")
    pt = pd.read_csv(MET / "roi_profit_targeting.csv")
    seg = pd.read_csv(MET / "segment_signals.csv")
    leak = pd.read_csv(MET / "smote_leakage.csv")
    opt = json.loads((MODELS / "best_blend.json").read_text())
    return comp, lift, ci, shap, prev, prev_ci, pt, seg, leak, opt


def build():
    comp, lift, ci, shap, prev, prev_ci, pt, seg, leak, opt = _load()
    N = {}
    x = comp.loc["XGBoost"]
    N["auc"] = f"{x.roc_auc:.3f}"
    N["auc_lgbm"], N["auc_rf"], N["auc_lr"] = (f"{comp.loc[m, 'roc_auc']:.3f}" for m in ["LightGBM", "Random Forest", "Logistic Regression"])
    N["acc"] = pct(x.accuracy, 1)
    N["cv_auc"] = f"{x.cv_auc_mean:.3f}"
    N["auc_ci"] = f"{ci['auc_ci'][0]:.3f}–{ci['auc_ci'][1]:.3f}"
    N["recall"] = x.recall
    N["missed_share"] = pct(1 - x.recall)  # churners missed at the 0.5 threshold
    N["blend_auc"] = f"{opt.get('blend_test_auc', opt['test_auc']):.3f}"

    base = (lift.churn_rate * lift.n).sum() / lift.n.sum()
    top10 = lift.churn_rate.iloc[0]
    N["top10"] = pct(top10)
    N["top10_ci"] = f"{pct(ci['top_decile_precision_ci'][0], 1)}–{pct(ci['top_decile_precision_ci'][1], 1)}"
    N["lift_x"] = f"{top10 / base:.1f}×"
    N["cap30"] = pct(lift.cum_capture.iloc[2])
    N["cap50"] = pct(lift.cum_capture.iloc[4])

    s = shap.set_index("feature").mean_abs_shap
    N["shap"] = {k: f"{s[k]:.3f}" for k in ["eqpdays", "months", "change_mou", "mou_momentum"] if k in s.index}
    N["shap_plain"] = [plain(k).lower() for k in list(s.index[:4])]

    def prev_row(scen_prefix, depth=10, success=0.20):
        r = prev[prev.scenario.str.startswith(scen_prefix) & (prev.depth_pct == depth) & (prev.success == success)]
        return r.iloc[0]

    asis, hi, mid = prev_row("Muestra"), prev_row("Alta"), prev_row("Media")
    N["asis_net"], N["asis_roi"] = usd(asis.net_impact), f"{asis.roi_pct:.0f}%"
    N["hi_net"], N["mid_net"] = usd(hi.net_impact), usd(mid.net_impact)
    N["hi_prec"], N["mid_prec"], N["asis_prec"] = pct(hi.precision), pct(mid.precision), pct(asis.precision)
    c = prev_ci.set_index(prev_ci.scenario.str.split(" ").str[0])
    N["asis_ci"] = f"{usd(c.loc['Muestra'].ci95_low)} to {usd(c.loc['Muestra'].ci95_high)}"
    N["hi_ci"] = f"{usd(c.loc['Alta'].ci95_low)} to {usd(c.loc['Alta'].ci95_high)}"

    def ptrow(prevalence, offer):
        return pt[(pt.prevalence == prevalence) & pt.offer.str.startswith(offer)].iloc[0]

    for key, (prv, off) in {"dr61": ("6.1%", "Device"), "lc61": ("6.1%", "Credito"),
                            "dr30": ("3.0%", "Device"), "lc30": ("3.0%", "Credito")}.items():
        r = ptrow(prv, off)
        N[key] = {"net": usd(r.net_impact), "roi": f"{r.roi_pct:.0f}%", "base": f"{r.pct_base:.1f}%",
                  "retained": f"{r.expected_retained:.0f}"}

    seg_i = seg.set_index(["signal", "segment"]).churn_rate
    N["t24_old"] = pct(seg_i.xs("device_age_tenure24+").filter(like="oldest").iloc[0], 1)
    N["t24_new"] = pct(seg_i.xs("device_age_tenure24+").filter(like="newest").iloc[0], 1)
    N["old_eq"] = pct(seg_i[("device_age_outside_renewal", "eqpdays > 540")], 1)
    N["new_eq"] = pct(seg_i[("device_age_outside_renewal", "eqpdays <= 540")], 1)
    m = seg_i.xs("tenure_months")
    N["t11_13"] = f"{100 * min(m['11'], m['12'], m['13']):.0f}–{100 * max(m['11'], m['12'], m['13']):.0f}%"
    N["t6_10"] = f"{100 * min(m[str(i)] for i in range(6, 11)):.0f}–{100 * max(m[str(i)] for i in range(6, 11)):.0f}%"
    low = seg[(seg.signal == "usage") & (seg.segment == "mou_Mean < 10")].iloc[0]
    N["low_use"], N["low_use_share"] = pct(low.churn_rate), pct(low.share_of_base, 1)
    flat = pd.concat([seg[seg.signal == "drop_blk_quartile"].churn_rate,
                      seg[seg.signal.isin(["overage", "care_calls"])].churn_rate])
    N["flat_range"] = f"{100 * flat.min():.0f}–{100 * flat.max():.0f}%"

    deep = (MET / "deep_analysis.txt").read_text(encoding="utf8")
    rev = re.search(r"rev_Mean medio: \$([\d.]+) \(base: \$([\d.]+)\)", deep)
    N["rev_top"], N["rev_base"] = rev.group(1), rev.group(2)

    a = leak[leak.scenario.str.startswith("A.") & (leak.model == "XGBoost")].iloc[0]
    cc = leak[leak.scenario.str.startswith("C.") & (leak.model == "XGBoost")].iloc[0]
    N["smote_acc"], N["smote_auc"], N["honest_auc"] = f"{cc.accuracy:.2f}", f"{cc.auc:.2f}", f"{a.auc:.2f}"

    # Pilot sizing: assumes ~18% churn in the contacted group (precision of the targeting at 6.1% churn is ~20%)
    N["n4"], N["n2"] = f"{n_per_arm(0.18, 0.04):,}", f"{n_per_arm(0.18, 0.02):,}"
    N.update(_insights())
    return N


def _insights():
    """Numbers from insights.py (renewal cliff, value, cost of inaction, handset, playbook)."""
    I = {}
    heat = pd.read_csv(MET / "insights_renewal_heatmap.csv")
    h = heat.set_index(["tenure_band", "device_band"]).churn_rate
    ten = heat[heat.tenure_band == "11-13"]
    I["cliff_min"], I["cliff_max"] = pct(ten.churn_rate.min()), pct(ten.churn_rate.max())
    I["cliff_newest"] = pct(h[("11-13", heat.device_band.iloc[0])])
    I["cliff_share"] = pct(ten.n.sum() / heat.n.sum())
    seg = pd.read_csv(MET / "segment_signals.csv")
    w = seg[(seg.signal == "tenure_window") & (seg.segment == "months 11-13")].iloc[0]
    I["cliff_churn"] = pct(w.churn_rate)

    rc = pd.read_csv(MET / "insights_revenue_churn.csv").set_index("Unnamed: 0")["value"]
    I["rev_churners"], I["rev_stayers"] = f"${rc['mean_rev_churners']:.0f}", f"${rc['mean_rev_stayers']:.0f}"
    tiers = pd.read_csv(MET / "insights_value_tiers.csv").set_index("rev")
    I["tier_low_rev"], I["tier_high_rev"] = f"${tiers.loc['Low value', 'mean_revenue']:.0f}", f"${tiers.loc['High value', 'mean_revenue']:.0f}"
    I["tier_x"] = f"{tiers.loc['High value', 'mean_revenue'] / tiers.loc['Low value', 'mean_revenue']:.1f}×"
    I["tier_low_churn"], I["tier_high_churn"] = pct(tiers.loc["Low value", "churn_rate"]), pct(tiers.loc["High value", "churn_rate"])

    coi = pd.read_csv(MET / "insights_cost_of_inaction.csv").set_index("monthly_churn")
    for key, pi in (("hi", 0.061), ("mid", 0.03)):
        I[f"coi_{key}_cust"] = f"{coi.loc[pi, 'customers_lost_per_month']:,.0f}"
        I[f"coi_{key}_month"] = usd(coi.loc[pi, "revenue_leaving_per_month"])
        I[f"coi_{key}_year"] = f"${coi.loc[pi, 'annualized_revenue_leaving'] / 1e6:.1f}M"

    thr = pd.read_csv(MET / "insights_device_threshold.csv").set_index("Unnamed: 0")["value"]
    I["dev_threshold"] = f"{thr['eqpdays_threshold_above_base']:.0f}"
    hand = pd.read_csv(MET / "insights_handset.csv").set_index(["group", "segment"]).churn_rate
    I["price_low"], I["price_high"] = pct(hand[("handset_price", "<= $30")]), pct(hand[("handset_price", "> $150")])
    I["refurb"], I["new_hand"] = pct(hand[("handset_type", "refurbished")]), pct(hand[("handset_type", "new")])

    play = pd.read_csv(MET / "insights_playbook.csv").set_index("segment")
    I["play"] = {}
    for name, r in play.iterrows():
        I["play"][name] = {"offer": r["offer"], "share": pct(r["pct_of_base"]), "churn": pct(r["churn_rate_sample"]),
                           "rev": f"${r['mean_revenue']:.0f}", "adj61": pct(r["churn_adj_6.1%"], 1),
                           "net61": usd(r["net_per_30d_6.1%"]), "roi61": f"{r['roi_pct_6.1%']:.0f}%",
                           "contact61": pct(r["contacted_pct_of_segment_6.1%"]),
                           "of_churners": pct(r["pct_of_churners"]), "retained61": f"{r['retained_6.1%']:.0f}"}
    I["play_total61"] = usd(play["net_per_30d_6.1%"].sum())
    I["play_total30"] = usd(play["net_per_30d_3.0%"].sum())
    I["unexplained"] = pct(play.loc["No clear mechanism", "pct_of_churners"])
    I["explained"] = pct(1 - play.loc["No clear mechanism", "pct_of_churners"])
    eff = pd.read_csv(MET / "insights_effect.csv").set_index("monthly_churn")
    e61, e30 = eff.loc[0.061], eff.loc[0.03]
    I["eff_retained61"] = f"{e61.retained:,.0f}"
    I["eff_contacted61"] = f"{e61.contacted:,.0f}"
    I["eff_rel61"], I["eff_rel30"] = pct(e61.reduction_relative, 1), pct(e30.reduction_relative, 1)
    I["eff_after61"] = pct(e61.churn_after, 2)
    I["eff_cpr61"] = f"${e61.cost_per_retained:,.0f}"
    I["eff_net61_raw"] = float(e61.net_per_30d)
    vc = pd.read_csv(MET / "validation_cohort.csv").set_index("split")
    I["auc_cohort"] = f"{vc.loc['oldest 70% of IDs -> newest 30%', 'auc']:.3f}"
    I["cohort_months"] = f"{vc.loc['oldest 70% of IDs -> newest 30%', 'median_months_test']:.0f}"
    I["random_months"] = f"{vc.loc['random stratified 70/30 (test set)', 'median_months_test']:.0f}"
    cs = pd.read_csv(MET / "calibration_summary.csv").set_index("split")
    I["brier"] = f"{cs.loc['random test', 'brier']:.3f}"
    I["ece"], I["ece_new"] = pct(cs.loc["random test", "ece"], 1), pct(cs.loc["newest cohort", "ece"], 1)
    rk = pd.read_csv(MET / "ranking_at_k.csv")
    def at(base, k=0.10):
        return rk[(rk.base.str.startswith(base)) & (rk.k == k)].iloc[0]
    s10, r10 = at("balanced"), at("real base")
    I["prec10_s"], I["rec10_s"], I["lift10_s"] = pct(s10.precision_at_k), pct(s10.recall_at_k), f"{s10.lift_at_k:.1f}×"
    I["prec10_r"], I["rec10_r"], I["lift10_r"] = pct(r10.precision_at_k), pct(r10.recall_at_k), f"{r10.lift_at_k:.1f}×"
    curve = pd.read_csv(MET / "insights_effect_curve.csv")
    hit = curve[curve.reduction_relative >= 0.10]
    I["succ_for_10"] = pct(hit.credit_uplift.iloc[0]) if len(hit) else "n/a"
    hit5 = curve[curve.reduction_relative >= 0.05]
    I["succ_for_5"] = pct(hit5.credit_uplift.iloc[0]) if len(hit5) else "n/a"
    dr = pd.read_csv(MET / "monitoring_drift.csv").set_index("variable")
    I["psi_score"] = f"{dr.loc['model_score', 'psi']:.2f}"
    I["psi_major"] = str(int((dr.status == "major").sum()))
    be = pd.read_csv(MET / "insights_breakeven.csv")
    def be_rev(offer, churn, prev=0.061):
        return f"${be[(be.offer == offer) & (be.churn_assumed == churn) & (be.prevalence == prev)].breakeven_monthly_revenue.iloc[0]:.0f}"
    I["be_device"], I["be_device_top"] = be_rev("Device Refresh", "segment-average churn"), be_rev("Device Refresh", "top-quintile churn")
    ps = pd.read_csv(MET / "parsimony_summary.csv").set_index("variant")
    I["n_features"] = f"{int(ps.loc['full', 'n_features'])}"
    I["k10_auc"], I["full_cv_auc"] = f"{ps.loc['top-10', 'auc']:.3f}", f"{ps.loc['full', 'auc']:.3f}"
    I["k10_top"], I["full_top"] = pct(ps.loc["top-10", "top_decile_precision"], 1), pct(ps.loc["full", "top_decile_precision"], 1)
    I["k10_share"] = pct(ps.loc["top-10", "auc"] / ps.loc["full", "auc"])
    I["k5_auc"] = f"{ps.loc['top-5', 'auc']:.3f}"
    I["cycle_delta"] = f"{ps.loc['cycle', 'delta_vs_full']:+.4f}"
    tf = pd.read_csv(MET / "parsimony_top_features.csv")
    I["k10_stable"] = str(int((tf.folds_selected == tf.folds_selected.max()).sum()))
    bm = pd.read_csv(MET / "churn_by_tenure_month.csv").set_index("months").churn_rate
    second = bm.loc[23:25]
    I["second_cliff"] = f"{100 * second.min():.0f}–{100 * second.max():.0f}%"
    dq = pd.read_csv(MET / "dq_issues.csv").set_index("check")
    dorm = dq.loc["Paying but not using: 0 minutes with a positive bill"]
    I["dq_dormant"], I["dq_dormant_n"] = pct(dorm.churn_rate), f"{dorm.n:,.0f}"
    I["dq_change"] = pct(dq.loc["Usage-change fields missing while usage present", "churn_rate"])
    I["dq_usage_missing"] = pct(dq.loc["All usage averages missing (rev_Mean ... roam_Mean)", "churn_rate"])
    hc = pd.read_csv(MET / "handling_cv_summary.csv").set_index("variant")
    I["dq_xgb_delta"] = f"{hc.loc['XGBoost + DQ fixes', 'delta']:+.4f}"
    I["dq_lr_delta"] = f"{hc.loc['LogReg + DQ fixes + log/winsorize', 'delta']:+.3f}"
    I["be_renewal"], I["be_renewal_top"] = be_rev("Renewal credit", "segment-average churn"), be_rev("Renewal credit", "top-quintile churn")
    return I


N = build()

if __name__ == "__main__":
    import pprint
    import sys

    sys.stdout.reconfigure(encoding="utf8")
    pprint.pprint(N)
