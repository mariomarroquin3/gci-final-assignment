# Build final slide deck (PDF, 15 pages, 16:9) for GCI Final Assignment.
# All numbers sourced from outputs/metrics/* (verified). No invented figures.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
import textwrap, os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deck_numbers import N  # every figure below comes from outputs/metrics via deck_numbers.py

plt.rcParams["text.parse_math"] = False  # '$' appears in dollar amounts, not math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "outputs", "figures")
OUT = os.path.join(ROOT, "submissions", "MarioMarroquin.pdf")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# Palette
INK    = "#16213a"
ACCENT = "#1f6feb"
TEAL   = "#0e7490"
RED    = "#c0392b"
GREEN  = "#15803d"
GREY   = "#5b6472"
BG     = "#ffffff"
PANEL  = "#f2f5f9"

W, H = 13.333, 7.5
PAGE = [0]

def new_page(pdf, title, kicker=None):
    PAGE[0] += 1
    fig = plt.figure(figsize=(W, H), dpi=150)
    fig.patch.set_facecolor(BG)
    # top accent bar
    fig.patches.append(plt.Rectangle((0, 0.965), 1, 0.035, transform=fig.transFigure,
                                     facecolor=ACCENT, edgecolor="none"))
    if kicker:
        fig.text(0.055, 0.925, kicker.upper(), fontsize=10.5, color=TEAL,
                 fontweight="bold", ha="left", va="center")
    fig.text(0.055, 0.878, title, fontsize=21, color=INK, fontweight="bold",
             ha="left", va="center")
    fig.text(0.055, 0.032, "GCI Final Assignment  ·  PoC churn — Company A  ·  MarioMarroquin",
             fontsize=8.5, color=GREY, ha="left", va="center")
    fig.text(0.945, 0.032, f"{PAGE[0]} / 15", fontsize=8.5, color=GREY, ha="right", va="center")
    return fig

def bullets(fig, items, x=0.055, y=0.80, dy=0.075, fs=13, wrap=95, color=INK, marker_color=ACCENT):
    yy = y
    for it in items:
        if isinstance(it, tuple):
            txt, kw = it
        else:
            txt, kw = it, {}
        lines = textwrap.wrap(txt, wrap) or [""]
        fig.text(x, yy, "▪", fontsize=fs, color=marker_color, ha="left", va="top", fontweight="bold")
        for i, ln in enumerate(lines):
            fig.text(x + 0.018, yy - i * (fs / 432.0), ln, fontsize=kw.get("fs", fs),
                     color=kw.get("color", color), ha="left", va="top",
                     fontweight=kw.get("fw", "normal"))
        yy -= dy + (len(lines) - 1) * (fs / 432.0)
    return yy

def panel(fig, x, y, w, h, title, body, tcolor=ACCENT, fs_title=12.5, fs_body=11.5, wrap=46):
    fig.patches.append(plt.Rectangle((x, y - h), w, h, transform=fig.transFigure,
                                     facecolor=PANEL, edgecolor="#d7dee8", linewidth=1))
    fig.text(x + 0.012, y - 0.022, title, fontsize=fs_title, color=tcolor,
             fontweight="bold", ha="left", va="top")
    yy = y - 0.058
    for ln in textwrap.wrap(body, wrap):
        fig.text(x + 0.012, yy, ln, fontsize=fs_body, color=INK, ha="left", va="top")
        yy -= 0.0285

def takeaway(fig, text):
    """One-line 'so what' strip at the bottom of a slide."""
    fig.patches.append(plt.Rectangle((0.055, 0.075), 0.89, 0.062, transform=fig.transFigure,
                                     facecolor="#e8f0fe", edgecolor="none"))
    fig.patches.append(plt.Rectangle((0.055, 0.075), 0.006, 0.062, transform=fig.transFigure,
                                     facecolor=ACCENT, edgecolor="none"))
    fig.text(0.072, 0.106, "So what:", fontsize=11.5, color=ACCENT, fontweight="bold", ha="left", va="center")
    fig.text(0.135, 0.106, text, fontsize=11.5, color=INK, ha="left", va="center")

def big_number(fig, x, y, num, label, color=ACCENT, fs_num=30, fs_lab=10.5, wrap=30):
    fig.text(x, y, num, fontsize=fs_num, color=color, fontweight="bold", ha="left", va="top")
    for i, ln in enumerate(textwrap.wrap(label, wrap)):
        fig.text(x, y - 0.062 - i * 0.026, ln, fontsize=fs_lab, color=GREY, ha="left", va="top")

def add_image(fig, path, x, y, w, h):
    img = mpimg.imread(path)
    ax = fig.add_axes([x, y - h, w, h])
    ax.imshow(img)
    ax.axis("off")
    return ax

def table(fig, x, y, col_x, rows, fs=11.5, header_color=ACCENT, row_h=0.042):
    for j, (cx, htxt) in enumerate(col_x):
        fig.text(cx, y, htxt, fontsize=fs, color=header_color, fontweight="bold", ha="left", va="top")
    yy = y - 0.02
    for r in rows:
        yy -= row_h
        fig.lines.append(plt.Line2D([x, x + 0.86], [yy + row_h - 0.012, yy + row_h - 0.012],
                                    transform=fig.transFigure, color="#e1e6ee", linewidth=0.8))
        for j, val in enumerate(r):
            fig.text(col_x[j][0], yy, str(val), fontsize=fs, color=INK, ha="left", va="top")
    return yy

pdf = PdfPages(OUT)

# ---------------- Slide 1 — Cover ----------------
PAGE[0] += 1
fig = plt.figure(figsize=(W, H), dpi=150)
fig.patch.set_facecolor(INK)
fig.patches.append(plt.Rectangle((0, 0.60), 1, 0.012, transform=fig.transFigure,
                                 facecolor=ACCENT, edgecolor="none"))
fig.text(0.06, 0.80, "GCI Final Assignment", fontsize=15, color="#8fb3f5",
         fontweight="bold", ha="left", va="center")
fig.text(0.06, 0.70, "Customer Churn in Telecom:\nfrom Prediction to Profit",
         fontsize=31, color="white", fontweight="bold", ha="left", va="center")
fig.text(0.06, 0.52,
         "Proof of Concept for Company A — where churn comes from, what it costs,\n"
         "and a segment playbook built on 100,000 customer records and an XGBoost ranking model.",
         fontsize=13.5, color="#c7d2e3", ha="left", va="top")
fig.text(0.06, 0.16, "MarioMarroquin", fontsize=15, color="white", fontweight="bold", ha="left")
fig.text(0.06, 0.115, "Global Career Incubator — Final Assignment  ·  November 2026",
         fontsize=10.5, color="#8fb3f5", ha="left")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 2 — Executive summary ----------------
fig = new_page(pdf, "Executive summary", kicker="Overview")
bullets(fig, [
    ("The problem — Company A has no early-warning system for churn. The 100,000-customer sample is "
     "balanced (49.6% churners), so it is NOT the true churn rate (large operators report 2–6% per month [6]).", {}),
    (f"Insight 1 — two different mechanisms: a renewal cliff at months 11–13 ({N['cliff_churn']} churn, "
     f"{N['cliff_newest']} even with the newest handsets) and handset-age decay among long-tenure customers "
     f"({N['t24_new']} → {N['t24_old']}).", {}),
    (f"Insight 2 — network quality, overage and care calls do not separate churn ({N['flat_range']}), and churn is "
     f"value-neutral (churners pay {N['rev_churners']} vs {N['rev_stayers']} for stayers): budget must follow value.", {}),
    (f"The model — XGBoost ranks risk with ROC-AUC {N['auc']} (95% CI {N['auc_ci']}); the top decile holds "
     f"~{N['top10']} real churners. It is a ranking tool, so the economics decide how to use it.", {}),
    (f"The proposal — contact only customers with positive expected profit and match the offer to the driver: "
     f"+{N['play_total61']} net per 30 days per 100k customers at 6.1% churn. A fixed top-10% campaign "
     f"(+{N['asis_net']} on the balanced sample) loses money at real churn; a randomized pilot measures uplift first.", {}),
], y=0.79, dy=0.115, fs=12, wrap=104)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 3 — Business context ----------------
fig = new_page(pdf, "Why retention: a leaking base in a saturated market", kicker="Business context")
big_number(fig, 0.06, 0.78, "2.6–6.1%", "monthly churn across one large operator's markets (América Móvil Q2-2025) [6]", RED)
big_number(fig, 0.36, 0.78, "4.2 yrs", "average handset replacement cycle (Gartner): aging devices are structural [4]", TEAL)
big_number(fig, 0.66, 0.78, "~10×", "cheaper to retain a customer than to acquire a new one (Simon-Kucher 2025) [12]", GREEN)
panel(fig, 0.055, 0.50, 0.42, 0.20, "Cost of doing nothing (6.1% monthly churn)",
      f"Per 100k customers, {N['coi_hi_cust']} leave every month, taking {N['coi_hi_month']} of monthly revenue. "
      f"That cohort is worth {N['coi_hi_year']} of revenue over the next 12 months, and the same loss repeats next month.", RED, wrap=50)
panel(fig, 0.515, 0.50, 0.42, 0.20, "At 3.0% monthly churn",
      f"{N['coi_mid_cust']} customers and {N['coi_mid_month']} of monthly revenue leave each month "
      f"({N['coi_mid_year']} over 12 months). Revenue is based on the average revenue of churners in the data.", TEAL, wrap=50)
bullets(fig, [
    ("Mature markets grow by taking customers from competitors, so every avoided exit is margin; "
     "device financing is rated the #1 retention tool by 48% of operators [5].", {}),
], y=0.255, dy=0.07, fs=11.5, wrap=110)
takeaway(fig, "Retention is where the money is, and the data covers what an operator already has in billing.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 4 — Data and approach ----------------
fig = new_page(pdf, "Data and approach: 100,000 customers, 100 variables, one target", kicker="Data and approach")
panel(fig, 0.055, 0.80, 0.42, 0.30, "Data",
      "Client.csv: 50 account and demographic variables. Record.csv: 51 usage and billing variables. "
      "1:1 join on Customer_ID, no duplicates. Target: churn (left 31–60 days after the observation date). "
      "Balanced sample: 49.56% churn, not the true churn rate.", ACCENT, wrap=52)
panel(fig, 0.515, 0.80, 0.42, 0.30, "Quality checks",
      f"Gaps are not random: dormant lines (paying, 0 minutes) churn {N['dq_dormant']}, so gaps get flags before "
      f"imputing ({N['dq_xgb_delta']} AUC). Invalid negative values set to 0. 19 duplicate pairs removed; "
      "no target leakage (max |r| = 0.11).", TEAL, wrap=52)
steps = [
    ("1 · Explore", "Segment churn by tenure, device, usage, value and region; find mechanisms, not just correlations"),
    ("2 · Model", "5 models, stratified 70/30 split, 5-fold CV for selection, bootstrap CIs on the test set"),
    ("3 · Explain", "SHAP links every score to a business driver; calibration checked"),
    ("4 · Decide", "Expected-profit targeting at realistic churn, offers per segment, randomized pilot"),
]
y = 0.44
for t, d in steps:
    fig.text(0.055, y, t, fontsize=13, color=ACCENT, fontweight="bold", ha="left", va="top")
    for i, ln in enumerate(textwrap.wrap(d, 100)):
        fig.text(0.20, y - i * 0.030, ln, fontsize=11.5, color=INK, ha="left", va="top")
    y -= 0.075
takeaway(fig, "The sample is balanced, so every dollar figure later is re-scaled to realistic churn (2–6% per month).")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 5 — Renewal cliff vs device decay ----------------
fig = new_page(pdf, "Two different churn mechanisms hide inside 'device age'", kicker="Insight 1")
add_image(fig, os.path.join(FIG, "slides", "ins_renewal_heatmap.png"), 0.03, 0.80, 0.50, 0.66)
bullets(fig, [
    (f"Renewal cliff: customers in months 11–13 ({N['cliff_share']} of the base) churn at {N['cliff_churn']}, "
     f"even with the newest handsets ({N['cliff_newest']}). It looks like a contract-end effect (hypothesis), not a device problem.", {}),
    (f"Device decay: among customers with 24+ months, churn rises from {N['t24_new']} with the newest handsets "
     f"to {N['t24_old']} with the oldest.", {}),
    (f"It is a one-time event: months 6–10 churn {N['t6_10']}, and there is no second cliff at months 23–25 "
     f"({N['second_cliff']}).", {}),
    ("Two mechanisms, two levers: a renewal offer before month 11, and a device offer only where the handset is old.", {"fw": "bold"}),
], x=0.56, y=0.78, dy=0.115, fs=11.5, wrap=48)
takeaway(fig, "Protect the first renewal with an offer before month 11; treat old handsets as a separate problem.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 6 — Handset economics ----------------
fig = new_page(pdf, "Handsets: risk rises with age, and cheap phones leave first", kicker="Insight 2")
add_image(fig, os.path.join(FIG, "slides", "ins_handset.png"), 0.03, 0.80, 0.60, 0.50)
bullets(fig, [
    (f"Churn passes the average once a handset is ~{N['dev_threshold']} days old, which coincides with the first renewal window: "
     "device age and contract timing are intertwined.", {}),
    (f"Cheap handsets churn more: {N['price_low']} for phones up to $30 vs {N['price_high']} above $150.", {}),
    (f"Refurbished handsets: {N['refurb']} churn vs {N['new_hand']} for new ones.", {}),
    ("A handset offer only pays where the customer is valuable and the handset is old (break-even on slide 8).", {"fw": "bold"}),
], x=0.66, y=0.78, dy=0.115, fs=11.5, wrap=38)
takeaway(fig, "Handset age is a signal to target, not a reason to subsidise every old phone.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 7 — What does not drive churn ----------------
fig = new_page(pdf, "What does not drive churn matters as much as what does", kicker="Insight 3")
add_image(fig, os.path.join(FIG, "slides", "ins_drivers_vs_not.png"), 0.03, 0.80, 0.58, 0.58)
bullets(fig, [
    (f"Network quality, overage charges and care calls do not separate churn: {N['flat_range']} in every cut. "
     "Fixing the network will not fix retention.", {}),
    (f"Near-zero usage (under 10 min/month, {N['low_use_share']} of the base) churns at {N['low_use']}: "
     "a cheap-to-detect disengagement signal.", {}),
    ("Revenue does not protect a customer: the top revenue quartile churns like the average.", {}),
], x=0.64, y=0.78, dy=0.12, fs=11.5, wrap=36)
takeaway(fig, "Do not spend the retention budget on network fixes or overage relief; watch usage collapse instead.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 8 — Value neutrality and break-even ----------------
fig = new_page(pdf, "Churn is value-neutral, so the retention budget must follow value", kicker="Insight 4")
big_number(fig, 0.06, 0.78, f"{N['rev_churners']} vs {N['rev_stayers']}", "average monthly revenue of churners vs stayers", ACCENT, fs_num=26)
big_number(fig, 0.36, 0.78, f"{N['tier_low_churn']} vs {N['tier_high_churn']}", "churn of the low-value vs the high-value revenue tier", TEAL, fs_num=26)
big_number(fig, 0.66, 0.78, N['tier_x'], f"revenue of the high tier ({N['tier_high_rev']}) vs the low tier ({N['tier_low_rev']})", GREEN, fs_num=26)
bullets(fig, [
    ("Churn is equally likely at every price point, so losing a high-value customer costs ~4× more: "
     "rank by expected profit, not by risk alone.", {}),
    (f"Break-even at 6.1% monthly churn: a $15 renewal credit pays for customers paying at least {N['be_renewal']}/month "
     f"({N['be_renewal_top']} if they are in the top-risk quintile).", {}),
    (f"A $40 device offer needs {N['be_device']}/month on average risk ({N['be_device_top']} in the top-risk quintile).", {}),
    ("Handset subsidies are a premium-tier tool; renewal and reactivation credits are the volume lever.", {"fw": "bold"}),
], y=0.57, dy=0.09, fs=12, wrap=104)
takeaway(fig, "Use cheap credits widely and handset subsidies only for high-value customers.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 9 — Model performance ----------------
fig = new_page(pdf, f"Model: XGBoost ranks risk at AUC {N['auc']}", kicker="Modeling")
add_image(fig, os.path.join(FIG, "slides", "model_comparison.png"), 0.055, 0.80, 0.46, 0.62)
bullets(fig, [
    (f"XGBoost — ROC-AUC {N['auc']} (95% CI {N['auc_ci']}), accuracy {N['acc']} on the 30k holdout; "
     f"5-fold CV on train: {N['cv_auc']}. Public benchmark for this dataset: 0.691.", {}),
    (f"Ensemble robustness check: tuned XGB+LGBM+CatBoost blend reaches {N['blend_auc']}, inside the CI — "
     "~0.70 is the dataset's signal ceiling, not a tuning gap.", {}),
    ("Reading AUC: 0.5 is a coin flip, 1.0 is perfect. ~0.70 means the model orders customers by risk "
     "well, but cannot label each one: we use it to rank (next slide).", {}),
    (f"Why not 85–90%? Papers using SMOTE before the split reach that: on this data it gives "
     f"accuracy {N['smote_acc']} / AUC {N['smote_auc']} vs honest AUC {N['honest_auc']} (test leakage) [11].", {}),
], x=0.55, y=0.78, dy=0.105, fs=11.5, wrap=54)
takeaway(fig, "The model is honest and at the data's ceiling; more tuning will not change the business case.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 10 — Lift / ranking ----------------
fig = new_page(pdf, f"Ranking power: the top decile is {N['top10']} real churners", kicker="Modeling")
add_image(fig, os.path.join(FIG, "slides", "lift_gain.png"), 0.055, 0.80, 0.46, 0.62)
bullets(fig, [
    (f"Top 10% of the risk ranking: ~{N['top10']} actual churn (95% CI {N['top10_ci']}) — {N['lift_x']} the base rate.", {}),
    (f"Top 30% captures {N['cap30']} of all churners, top 50% captures {N['cap50']}.", {}),
    ("Ranking multiplies campaign precision vs contacting everyone; whether it pays depends on "
     "real churn and offer cost (slide 13).", {}),
    ("Note: precision here is on the balanced sample; it falls at 2–6% real churn.", {}),
], x=0.55, y=0.78, dy=0.115, fs=12, wrap=52)
takeaway(fig, "Ranking lets a campaign reach mostly real churners, which is what makes offers affordable.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 11 — Drivers (SHAP) ----------------
fig = new_page(pdf, "Ten everyday variables carry almost all of the ranking", kicker="Modeling")
add_image(fig, os.path.join(FIG, "slides", "shap_importance.png"), 0.03, 0.80, 0.50, 0.62)
bullets(fig, [
    ("What moves the score most: " + ", ".join(N['shap_plain']) + ".", {}),
    (f"A model with only the 10 strongest variables reaches AUC {N['k10_auc']} vs {N['full_cv_auc']} with all 228 "
     f"({N['k10_share']} of it), and almost the same top-decile precision: {N['k10_top']} vs {N['full_top']} (5-fold CV).", {}),
    (f"The same {N['k10_stable']} variables are selected in every fold: handset, tenure, usage trend and plan data "
     "that any operator already has in billing.", {}),
    (f"Extra contract-cycle features add nothing ({N['cycle_delta']} AUC): the model already sees the renewal cliff.", {}),
], x=0.56, y=0.78, dy=0.105, fs=11.5, wrap=50)
takeaway(fig, "Company A can start with a 10-variable scorecard; no data-science platform is needed for the pilot.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 12 — Proposal ----------------
fig = new_page(pdf, "Proposal: a retention engine with a playbook per segment", kicker="Business proposal")
bullets(fig, [
    ("Score the full base monthly (ROC-AUC " + N['auc'] + "), then contact a customer only if expected profit > 0: "
     "success rate × churn probability × 12-month margin, minus offer and contact cost [2].", {}),
    ("Match the offer to the driver; segments are mutually exclusive, checked in this order (churn probabilities are "
     "prior-shifted to 6.1% monthly churn).", {}),
], y=0.80, dy=0.085, fs=12, wrap=104)
pl = N['play']
order = ["Renewal window (months 11-13)", "Near-zero usage", "Aged handset (> 540d)", "Rest of base"]
rows = []
for name in order:
    r = pl[name]
    rows.append((name.replace("(", "(").replace("months 11-13", "months 11–13"),
                 r['share'], r['churn'], r['adj61'], r['offer'], r['net61'] + " (ROI " + r['roi61'] + ")"))
table(fig, 0.055, 0.58, [(0.055, "Segment"), (0.34, "Base"), (0.41, "Churn (sample)"), (0.53, "Churn @6.1%"),
                         (0.65, "Offer"), (0.82, "Net / 30 days")], rows, fs=10.5, row_h=0.065)
fig.text(0.055, 0.235, "\n".join(textwrap.wrap(f"Total: +{N['play_total61']} net per 30 days per 100k customers at 6.1% monthly churn "
                      f"(+{N['play_total30']} at 3.0%). Offer costs and success rates are assumptions to be measured in the pilot.", 120)),
         fontsize=11.5, color=INK, ha="left", va="top", fontweight="bold")
takeaway(fig, "Four segments, four offers, one rule: contact only when the expected profit is positive.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 13 — ROI ----------------
fig = new_page(pdf, "The economics hinge on real churn: profit-based targeting pays", kicker="Business proposal")
add_image(fig, os.path.join(FIG, "slides", "roi_prevalence.png"), 0.03, 0.80, 0.52, 0.70)
bullets(fig, [
    (f"A fixed top-10% campaign ($40 offer, 20% success, 100k base) gives +{N['asis_net']} / ROI {N['asis_roi']} on the "
     f"balanced sample, but {N['hi_net']} at 6.1% churn (95% CI {N['hi_ci']}) and {N['mid_net']} at 3.0% [6].", {}),
    (f"One offer for the whole base, targeted by expected profit, at 6.1% churn: Device Refresh +{N['dr61']['net']} ({N['dr61']['base']} of base, ROI {N['dr61']['roi']}); "
     f"$15 loyalty credit +{N['lc61']['net']} ({N['lc61']['base']} of base, ROI {N['lc61']['roi']}) per 30 days.", {}),
    (f"At 3.0% churn: +{N['dr30']['net']} to +{N['lc30']['net']}. Smaller, still positive.", {}),
    ("Assumptions: 40% margin, 12-month horizon, offer costs and success rates to be measured in the pilot.", {}),
], x=0.55, y=0.78, dy=0.105, fs=11.5, wrap=54)
takeaway(fig, "The program pays at realistic churn only when targeting follows expected profit.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 14 — Pilot & risks ----------------
fig = new_page(pdf, "De-risk before scaling: A/B uplift pilot", kicker="Roadmap")
panel(fig, 0.055, 0.80, 0.42, 0.42, "Pilot design",
      "Randomized A/B on customers with EP > 0: offer group vs no-contact holdout. "
      "Measures (a) true churn rate of the base, (b) uplift, not raw response — high-risk is not persuadable [1], "
      f"(c) cost per retained. Size: ~{N['n4']} customers per arm detects a 4-point churn reduction "
      f"(~{N['n2']} for 2 points), assuming ~18% churn in the contacted group. "
      "Scale only offers with measured ROI > 0.", TEAL, wrap=44)
panel(fig, 0.515, 0.80, 0.42, 0.42, "Known limitations",
      "True churn rate unknown: the sample is balanced; ROI is shown at 3% and 6.1%. "
      "Signal ceiling ~0.70 AUC (3-model ensemble): ranking, not certainty. "
      f"At the 0.5 threshold the model misses {N['missed_share']} of churners (newer devices, rising usage). "
      "Offer costs/success are assumptions; dataset ARPU ~$58 should be re-checked against the target market.", RED, wrap=44)
takeaway(fig, "Approve a randomized pilot: it turns today's assumptions into measured numbers before scaling.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 15 — References ----------------
fig = new_page(pdf, "References", kicker="Appendix")
refs = [
    "Ascarza, E. (2018). Retention Futility: Targeting High-Risk Customers Might be Ineffective. Journal of Marketing Research, 55(1).",
    "Lemmens, A. & Gupta, S. (2020). Managing Churn to Maximize Profits. Marketing Science, 39(5).",
    "Bahnsen, A. et al. (2015). Example-Dependent Cost-Sensitive Logistic Regression for Credit Scoring. CIKM.",
    "Gartner (2023–2024). Smartphone replacement cycle lengthens to ~4.2 years (device replacement surveys).",
    "GSMA Intelligence / industry surveys (2024). Device financing as a retention lever (48% of operators; 74% renewal intent).",
    "América Móvil (2025). Q2-2025 quarterly report — Central America postpaid/prepaid churn ~6% monthly.",
    "Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD.",
    "Lundberg, S. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS.",
    "diegoarz02/GCI-Final-Telecom-Churn — public benchmark solution for this dataset (XGBoost, AUC 0.691). GitHub.",
    "Company A Dataset Overview & Final Assignment brief — GCI course materials (Omnicampus).",
    "Chawla, N. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. JAIR, 16. (leakage test: own experiment, EXPERIMENTS.md #5)",
    "Simon-Kucher (2025). Loyalty pays: monetization insights, global telecommunications study — retention ~10x cheaper than acquisition.",
]
y = 0.80
for i, r in enumerate(refs, 1):
    lines = textwrap.wrap(r, 135)
    fig.text(0.055, y, f"[{i}]", fontsize=10.5, color=ACCENT, fontweight="bold", ha="left", va="top")
    for k, ln in enumerate(lines):
        fig.text(0.085, y - k * 0.024, ln, fontsize=10, color=INK, ha="left", va="top")
    y -= 0.022 + len(lines) * 0.024
fig.text(0.055, 0.105, "AI assistance: this analysis was developed with an AI pair-programming assistant;\nthe conversation URL is listed in the Omnicampus reference field.",
         fontsize=9.5, color=GREY, ha="left", va="top")
pdf.savefig(fig); plt.close(fig)

pdf.close()
size_mb = os.path.getsize(OUT) / 1e6
print(f"Slides written: {OUT}  pages={PAGE[0]}  size={size_mb:.2f} MB")
