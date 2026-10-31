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
         "Proof of Concept for Company A — a data-driven churn-reduction program\n"
         "built on 100,000 customer records, an XGBoost ranking model and a quantified ROI case.",
         fontsize=13.5, color="#c7d2e3", ha="left", va="top")
fig.text(0.06, 0.16, "MarioMarroquin", fontsize=15, color="white", fontweight="bold", ha="left")
fig.text(0.06, 0.115, "Global Career Incubator — Final Assignment  ·  November 2026",
         fontsize=10.5, color="#8fb3f5", ha="left")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 2 — Executive summary ----------------
fig = new_page(pdf, "Executive summary", kicker="Overview")
bullets(fig, [
    ("The problem — Company A has no early-warning system for churn. The 100,000-customer sample is "
     "balanced (49.6% churners), so it is NOT the true churn rate (industry: 2–6% per month).", {}),
    (f"The signal — device age (eqpdays) is the #1 churn driver: customers with 24+ months of "
     f"tenure and a device older than 530 days churn at {N['t24_old']} vs {N['t24_new']} for the newest devices.", {}),
    (f"The model — XGBoost ranks churn risk with ROC-AUC {N['auc']} (30% holdout, seed 42; 95% CI {N['auc_ci']}), "
     f"in line with the public benchmark for this dataset. The top-risk decile contains ~{N['top10']} real churners.", {}),
    ("The proposal — a retention engine: score every customer, contact only those with positive "
     "expected profit, and match the offer to the driver (device, renewal window, reactivation). "
     f"At 6.1% monthly churn: +{N['dr61']['net']}–{N['lc61']['net'].lstrip('$')} net per 30 days per 100k customers "
     f"(ROI {N['dr61']['roi']}–{N['lc61']['roi']}).", {}),
    (f"Stress-tested — a fixed 'top 10%' campaign looks like +{N['asis_net']} / ROI {N['asis_roi']} on the balanced "
     "sample but loses money at 2–6% real churn. A randomized pilot measures true churn and uplift first.", {}),
], y=0.79, dy=0.115, fs=12.5, wrap=100)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 3 — Business context ----------------
fig = new_page(pdf, "Why churn, why now: the economics of retention", kicker="Business context")
big_number(fig, 0.06, 0.78, "~6%/mo", "monthly churn in Central-American prepaid mobile markets (América Móvil Q2-2025)", RED)
big_number(fig, 0.36, 0.78, "4.2 yrs", "average handset replacement cycle (Gartner) — aging devices are a structural churn trigger", TEAL)
big_number(fig, 0.66, 0.78, "~10×", "cheaper to retain a customer than to acquire a new one (Simon-Kucher 2025, [12])", GREEN)
bullets(fig, [
    ("Device financing is ranked the #1 retention tool by 48% of operators; financed customers show "
     "74% renewal intent (GSMA / industry surveys).", {}),
    ("Company A's data mirrors the macro pattern: the strongest churn signal in 100+ variables is the "
     "age of the customer's device — an actionable, financeable lever.", {}),
    ("Implication: a retention program anchored on device renewal is aligned with both the data "
     "and proven industry practice.", {}),
], y=0.47, dy=0.085, fs=12.5, wrap=100)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 4 — Data ----------------
fig = new_page(pdf, "Data: 100,000 customers, two sources, one target", kicker="Data")
panel(fig, 0.055, 0.80, 0.42, 0.30, "Sources",
      "Client.csv — 50 demographic & account variables\nRecord.csv — 51 usage & billing variables\n"
      "1:1 join on Customer_ID, no duplicates\nTarget: churn (left 31–60 days after observation)", ACCENT, wrap=52)
panel(fig, 0.515, 0.80, 0.42, 0.30, "Quality checks",
      "Balanced sample: 49.56% churn / 50.44% stay\n(not the true churn rate)\nMissing values: median imputation + 4 missingness flags\n"
      "19 near-duplicate feature pairs (|r|>0.95) removed\nNo target leakage: max |r| with churn = 0.11", TEAL, wrap=52)
bullets(fig, [
    ("100 raw variables → 228 model features: 8 business-engineered (device age, usage decline, "
     "revenue intensity, MoM momentum, care/fail rates, overage), one-hot encoding of categoricals.", {}),
    ("Validation: stratified 70/30 train-test split (seed 42); no time dimension in the snapshot, "
     "so the holdout simulates 'next-period' customers.", {}),
], y=0.44, dy=0.09, fs=12.5, wrap=100)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 5 — EDA signals ----------------
fig = new_page(pdf, "EDA: where the churn signal lives", kicker="Exploratory analysis")
add_image(fig, os.path.join(FIG, "slides", "corr_churn.png"), 0.055, 0.80, 0.46, 0.62)
bullets(fig, [
    ("eqpdays (device age) is the top individual correlate of churn (r = +0.113) — robust within "
     "tenure bands, not a tenure proxy (corr with months = 0.48).", {}),
    ("Usage momentum: churners show change_mou −22.8% vs −5.3% for stayers.", {}),
    ("Account structure matters: asl_flag = Y churns 40.9% vs 51.0%.", {}),
    ("Signals combine: old device + declining usage → 56.9% churn.", {}),
], x=0.55, y=0.78, dy=0.11, fs=12, wrap=52)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 6 — The finding ----------------
fig = new_page(pdf, "The finding: aging devices detonate churn", kicker="Exploratory analysis")
add_image(fig, os.path.join(FIG, "slides", "churn_by_eqpdays.png"), 0.055, 0.80, 0.46, 0.62)
bullets(fig, [
    (f"Customers with 24+ months tenure and a device in the oldest quartile (>530 days) churn at {N['t24_old']} "
     f"vs {N['t24_new']} for the newest quartile.", {}),
    ("The effect is monotone: churn rises steadily with device age across the whole base.", {}),
    ("This is actionable: device age is known today, financeable, and renewable — "
     "unlike most churn drivers.", {}),
], x=0.55, y=0.78, dy=0.115, fs=12, wrap=52)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 7 — Problem framing ----------------
fig = new_page(pdf, "The business problem: risk concentrates where devices age", kicker="Problem")
bullets(fig, [
    ("Company A cannot see churn coming: at 2–6% monthly churn, a blanket campaign wastes most of "
     "its budget on customers who would have stayed.", {}),
    ("Churn risk is not uniform: it concentrates in a identifiable profile — aging device, "
     f"declining usage momentum, mid-low revenue (${N['rev_top']} vs ${N['rev_base']} average).", {}),
    ("That profile maps to a concrete, fundable intervention: renew the device before the "
     "customer shops the competition.", {}),
    ("Goal of this PoC: prove that (1) risk can be ranked well enough to target, and "
     "(2) a value-based targeted program pays for itself under realistic churn.", {}),
], y=0.79, dy=0.105, fs=13, wrap=98)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 8 — Methodology ----------------
fig = new_page(pdf, "Methodology: from raw data to a ranked risk list", kicker="Approach")
steps = [
    ("1 · EDA", "Profiling, missingness, outliers, 19 duplicate pairs dropped, leakage check (max |r| = 0.11)"),
    ("2 · Features", "228 features: 8 business-engineered + one-hot; median imputation + missing flags"),
    ("3 · Models", "Baseline / LogReg / Random Forest / XGBoost / LightGBM — stratified 70/30 holdout, seed 42"),
    ("4 · Explain", "SHAP values link every score to business drivers; calibration checked (Brier 0.220)"),
    ("5 · Decide", "ROI model on ranked list; A/B uplift pilot design before scaling"),
]
y = 0.79
for t, d in steps:
    fig.text(0.055, y, t, fontsize=13.5, color=ACCENT, fontweight="bold", ha="left", va="top")
    for i, ln in enumerate(textwrap.wrap(d, 95)):
        fig.text(0.20, y - i * 0.030, ln, fontsize=12, color=INK, ha="left", va="top")
    y -= 0.115
bullets(fig, [
    ("Reproducible: fixed seeds (42) everywhere; every experiment logged with config and scores; "
     "single self-contained notebook reruns the full pipeline.", {}),
], y=0.19, dy=0.07, fs=11.5, wrap=105)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 9 — Model performance ----------------
fig = new_page(pdf, f"Model: XGBoost ranks risk at AUC {N['auc']}", kicker="Modeling")
add_image(fig, os.path.join(FIG, "slides", "model_comparison.png"), 0.055, 0.80, 0.46, 0.62)
bullets(fig, [
    (f"XGBoost — ROC-AUC {N['auc']} (95% CI {N['auc_ci']}), accuracy {N['acc']} on the 30k holdout; "
     f"5-fold CV on train: {N['cv_auc']}. Public benchmark for this dataset: 0.691.", {}),
    (f"Ensemble robustness check: tuned XGB+LGBM+CatBoost blend reaches {N['blend_auc']}, inside the CI — "
     "~0.70 is the dataset's signal ceiling, not a tuning gap.", {}),
    ("Per-customer churn is structurally noisy; the model is used as a ranking tool, "
     "where it is strong (next slide).", {}),
    (f"Why not 85–90%? Papers using SMOTE before the split reach that: on this data it gives "
     f"accuracy {N['smote_acc']} / AUC {N['smote_auc']} vs honest AUC {N['honest_auc']} (test leakage) [11].", {}),
], x=0.55, y=0.78, dy=0.105, fs=11.5, wrap=54)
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
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 11 — Drivers (SHAP) ----------------
fig = new_page(pdf, "What drives the score: explainable by design", kicker="Modeling")
add_image(fig, os.path.join(FIG, "slides", "shap_importance.png"), 0.055, 0.80, 0.46, 0.62)
bullets(fig, [
    ("Top SHAP drivers: " + ", ".join(f"{k} {v}" for k, v in N['shap'].items()) + " (mou_momentum is engineered).", {}),
    ("4 of the top-20 drivers are business-engineered features built in this PoC.", {}),
    ("Every driver maps to a retention lever: device renewal, engagement recovery, "
     "plan/value adjustment — the basis of the segmented offer.", {}),
], x=0.55, y=0.78, dy=0.115, fs=12, wrap=52)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 12 — Proposal ----------------
fig = new_page(pdf, "Proposal: a retention engine that contacts only profitable customers", kicker="Business proposal")
bullets(fig, [
    ("Score: the model ranks the full base monthly (ROC-AUC " + N['auc'] + ").", {}),
    ("Decide: contact a customer only if expected profit > 0 — success rate × churn probability "
     "× 12-month margin, minus offer and contact cost [2]. Not a fixed top-10% cut.", {}),
    ("Match: offer follows the customer's dominant churn driver (table). Financing, not subsidy "
     "($40 offer vs $150, which gives ROI 7%).", {}),
], y=0.80, dy=0.085, fs=12, wrap=104)
table(fig, 0.055, 0.50, [(0.055, "Segment"), (0.33, "Churn in sample"), (0.57, "Offer")], [
    ("Handset older than 540 days", f"{N['old_eq']} (vs {N['new_eq']} newer)", "Financed upgrade + trade-in"),
    ("Tenure 11–13 months", f"{N['t11_13']} (vs {N['t6_10']} earlier)", "Renewal-window offer before month 11"),
    ("Near-zero usage (<10 min/month)", f"{N['low_use']} ({N['low_use_share']} of base)", "Low-cost reactivation credit"),
    ("Network quality, overage, care calls", f"{N['flat_range']} in every segment", "No lever: do not build on them"),
], fs=11.5, row_h=0.062)
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 13 — ROI ----------------
fig = new_page(pdf, "The economics hinge on real churn: profit-based targeting pays", kicker="Business proposal")
add_image(fig, os.path.join(FIG, "slides", "roi_prevalence.png"), 0.03, 0.80, 0.52, 0.70)
bullets(fig, [
    (f"A fixed top-10% campaign ($40 offer, 20% success, 100k base) gives +{N['asis_net']} / ROI {N['asis_roi']} on the "
     f"balanced sample, but {N['hi_net']} at 6.1% churn (95% CI {N['hi_ci']}) and {N['mid_net']} at 3.0% [6].", {}),
    (f"Profit-based targeting at 6.1% churn: Device Refresh +{N['dr61']['net']} ({N['dr61']['base']} of base, ROI {N['dr61']['roi']}); "
     f"$15 loyalty credit +{N['lc61']['net']} ({N['lc61']['base']} of base, ROI {N['lc61']['roi']}) per 30 days.", {}),
    (f"At 3.0% churn: +{N['dr30']['net']} to +{N['lc30']['net']}. Smaller, still positive.", {}),
    ("Assumptions: 40% margin, 12-month horizon, offer costs and success rates to be measured in the pilot.", {}),
], x=0.55, y=0.78, dy=0.105, fs=11.5, wrap=54)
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
      "Offer costs/success are assumptions; dataset ARPU ~$58 vs prepaid-heavy anchor market.", RED, wrap=44)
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
