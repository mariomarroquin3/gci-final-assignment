"""Every number quoted in the deck / notebook text, read from outputs/metrics/*.

build_slides.py and build_notebook.py import `N` from here instead of typing figures by hand, so a
re-run of the pipeline updates the narrative too. tests/test_deck_numbers.py checks that the PDF
contains these values.
"""
import json
import math
import re

import pandas as pd

from common import MET, MODELS

BENCHMARK_AUC = 0.691  # public solution for this dataset (diegoarz02/GCI-Final-Telecom-Churn), external


def usd(v, k=True):
    """-17540 -> '−$18k'; 249800 -> '$250k'."""
    sign = "−" if v < 0 else ""
    v = abs(v)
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
    return N


N = build()

if __name__ == "__main__":
    import pprint
    import sys

    sys.stdout.reconfigure(encoding="utf8")
    pprint.pprint(N)
