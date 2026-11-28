# Build final slide deck (PDF, 15 pages, 16:9) for GCI Final Assignment.
# All numbers sourced from outputs/metrics/* (verified). No invented figures.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrow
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
PANEL  = "#f5f8fc"
EDGE   = "#9ec5fe"
ORANGE = "#ed7d31"
MUTED  = "#b4bcc8"

# Section tracker (the GCI reference decks repeat a table of contents with the current section highlighted)
SECTIONS = ["Context", "Diagnosis", "Model", "Proposal"]
SECTION_OF = {3: "Context", 4: "Context", 5: "Diagnosis", 6: "Diagnosis", 7: "Diagnosis", 8: "Diagnosis",
              9: "Diagnosis", 10: "Model", 11: "Model", 12: "Proposal", 13: "Proposal", 14: "Proposal"}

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
    current = SECTION_OF.get(PAGE[0])
    if current or PAGE[0] == 2:
        x = 0.945
        for i, name in enumerate(reversed(SECTIONS)):
            on = name == current
            t = fig.text(x, 0.925, f"{len(SECTIONS) - i}. {name}", fontsize=9.5, ha="right", va="center",
                         color=ACCENT if on else MUTED, fontweight="bold" if on else "normal")
            x -= 0.012 + 0.0068 * len(f"{len(SECTIONS) - i}. {name}")
    return fig


def rbox(fig, x, y, w, h, title=None, items=(), title_color=ACCENT, fs=11.5, wrap=60, mark="✓", face=PANEL, edge=EDGE):
    """Rounded box with an optional title and check-marked lines (style of the GCI reference decks)."""
    fig.patches.append(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, facecolor=face, edgecolor=edge, linewidth=1.6))
    yy = y - 0.03
    if title:
        fig.text(x + 0.018, yy, title, fontsize=13, color=title_color, fontweight="bold", ha="left", va="top")
        yy -= 0.058
    for it in items:
        lines = textwrap.wrap(it, wrap)
        fig.text(x + 0.018, yy, mark, fontsize=fs, color=title_color, ha="left", va="top", fontweight="bold")
        for i, ln in enumerate(lines):
            fig.text(x + 0.040, yy - i * (fs / 400.0), ln, fontsize=fs, color=INK, ha="left", va="top")
        yy -= (len(lines)) * (fs / 400.0) + 0.022
    return yy


def badge(fig, x, y, text, fs=17, w=None, color=ORANGE):
    """Orange call-out for a key number."""
    w = w or 0.0092 * len(text) * fs / 15 + 0.028
    fig.patches.append(FancyBboxPatch((x, y - 0.062), w, 0.062, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=color, edgecolor="none"))
    fig.text(x + w / 2, y - 0.031, text, fontsize=fs, color="white", fontweight="bold", ha="center", va="center")
    return x + w


def arrow(fig, x, y, dx=0.04):
    fig.patches.append(FancyArrow(x, y, dx, 0, width=0.03, head_width=0.07, head_length=0.02,
                                  length_includes_head=True, transform=fig.transFigure,
                                  facecolor="#dbe7fb", edgecolor=EDGE, linewidth=1.2))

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
    fig.patches.append(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, facecolor=PANEL, edgecolor=EDGE, linewidth=1.4))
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
    text_h = fs / (H * 72)  # text height in figure units

    def rule(yline, color="#e1e6ee", lw=0.8):
        fig.lines.append(plt.Line2D([x, 0.94], [yline, yline], transform=fig.transFigure, color=color, linewidth=lw))

    yy = y - 0.02
    rule(y - text_h - (0.02 + row_h - text_h) / 2, color="#c5cede", lw=1.0)  # under the header
    for i, r in enumerate(rows):
        yy -= row_h
        if i < len(rows) - 1:
            rule(yy - text_h - (row_h - text_h) / 2)  # in the gap below this row
        for j, val in enumerate(r):
            fig.text(col_x[j][0], yy, str(val), fontsize=fs, color=INK, ha="left", va="top")
    return yy

pdf = PdfPages(OUT)

# ---------------- Slide 1 — Cover ----------------
PAGE[0] += 1
fig = plt.figure(figsize=(W, H), dpi=150)
fig.patch.set_facecolor(INK)
fig.text(0.06, 0.84, "GCI World 2026 · Final Assignment", fontsize=14, color="#8fb3f5", fontweight="bold", ha="left", va="center")
fig.text(0.06, 0.72, "Customer Churn in Telecom:" + "\n" + "from Prediction to Profit",
         fontsize=31, color="white", fontweight="bold", ha="left", va="center")
fig.text(0.06, 0.575, "Proof of Concept for Company A: why customers leave, what it costs," + "\n" +
         "and a retention playbook built on 100,000 customer records.", fontsize=13.5, color="#c7d2e3", ha="left", va="top")
fig.patches.append(FancyBboxPatch((0.06, 0.18), 0.50, 0.25, boxstyle="round,pad=0,rounding_size=0.015",
                                  transform=fig.transFigure, facecolor="#22304f", edgecolor="#3b4f7a", linewidth=1.2))
fig.text(0.08, 0.395, "Table of contents", fontsize=14, color="white", fontweight="bold", ha="left", va="center")
for i, (name, desc) in enumerate([("Context", "why retention, data and approach"),
                                  ("Diagnosis", "where churn comes from"),
                                  ("Model", "how risk is ranked"),
                                  ("Proposal", "what to do, how much, how")]):
    fig.text(0.085, 0.345 - i * 0.04, f"{i + 1}.  {name}", fontsize=12.5, color="white", fontweight="bold", ha="left", va="center")
    fig.text(0.22, 0.345 - i * 0.04, desc, fontsize=11.5, color="#c7d2e3", ha="left", va="center")
fig.text(0.64, 0.24, "MarioMarroquin", fontsize=15, color="white", fontweight="bold", ha="left")
fig.text(0.64, 0.20, "Matsuo-Iwasawa Lab, The University of Tokyo", fontsize=10.5, color="#8fb3f5", ha="left")
fig.text(0.64, 0.17, "November 2026", fontsize=10.5, color="#8fb3f5", ha="left")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 2 — Executive summary ----------------
fig = new_page(pdf, "Executive summary: from guessing to a measured retention engine", kicker="Overview")
rbox(fig, 0.055, 0.80, 0.38, 0.62, "Today", [
    "No early-warning system: churn is noticed once customers have left.",
    f"At 6.1% monthly churn, {N['coi_hi_cust']} customers and {N['coi_hi_month']} of monthly revenue leave per 100k.",
    f"The obvious levers do not separate churn: network quality, overage and care calls all sit at {N['flat_range']}.",
    "A blanket top-10% handset campaign looks profitable on the balanced sample but loses money at real churn.",
], title_color=GREY, wrap=40, mark="•", face="#f7f7f9", edge="#c9ced8", fs=13)
arrow(fig, 0.447, 0.49)
rbox(fig, 0.50, 0.80, 0.445, 0.62, "With the retention engine", [
    f"Why: five mechanisms explain {N['explained']} of churners (first renewal at months 11–13: {N['cliff_churn']} churn).",
    f"What: XGBoost ranks every customer (ROC-AUC {N['auc']}); contact only when expected profit > 0, "
    "with one offer per mechanism.",
    f"How much: ~{N['eff_retained61']} customers kept a month per 100k (−{N['eff_rel61']} churn, +{N['play_total61']} "
    f"net / 30 days); −10% needs offers that keep ~{N['succ_for_10']} of would-be churners.",
    "How: a 90-day randomized pilot with a no-contact control, then a monthly cycle.",
], wrap=47, fs=13)
takeaway(fig, "Approve a 90-day pilot to measure how well each offer works before scaling.")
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
     "48% of industry executives name device financing as its #1 retention benefit [5].", {}),
], y=0.255, dy=0.07, fs=11.5, wrap=110)
takeaway(fig, "Retention is where the money is, and the data covers what an operator already has in billing.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 4 — Data and approach ----------------
fig = new_page(pdf, "Data and approach: 100,000 customers, 100 variables, one target", kicker="Data and approach")
panel(fig, 0.055, 0.80, 0.42, 0.30, "Data",
      "Client.csv: 50 account and demographic variables. Record.csv: 51 usage and billing variables. "
      "1:1 join on Customer_ID, no duplicates [10]. Target: churn (left 31–60 days after the observation date). "
      "Balanced sample: 49.56% churn, not the true churn rate.", ACCENT, wrap=52)
panel(fig, 0.515, 0.80, 0.42, 0.30, "Quality checks",
      f"Gaps are not random: dormant lines (paying, 0 minutes) churn {N['dq_dormant']}, so gaps get flags before "
      f"imputing ({N['dq_xgb_delta']} AUC). Invalid negative values set to 0. 19 duplicate pairs removed; "
      "no target leakage (max |r| = 0.11).", TEAL, wrap=52)
steps = [
    ("1 · Explore", "Segment churn by tenure, device, usage, value and region; find mechanisms, not just correlations"),
    ("2 · Model", "5 models, stratified 70/30 split, 5-fold CV for selection, bootstrap CIs on the test set"),
    ("3 · Explain", "SHAP links every score to a business driver; reliability diagram, Brier score and an out-of-cohort test"),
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

# ---------------- Slide 5 — Where churn comes from ----------------
fig = new_page(pdf, f"Where churn comes from: five mechanisms explain {N['explained']} of churners", kicker="Diagnosis")
add_image(fig, os.path.join(FIG, "slides", "ins_churn_sources.png"), 0.03, 0.80, 0.56, 0.60)
x_ = badge(fig, 0.62, 0.81, f"{N['explained']} explained", fs=15)
badge(fig, x_ + 0.012, 0.81, f"{N['unexplained']} unexplained", fs=15, color=GREY)
pl = N['play']
bullets(fig, [
    (f"Renewal window {pl['Renewal window (months 11-13)']['of_churners']} and aged handsets "
     f"{pl['Aged handset (> 540d)']['of_churners']} of churners: the two big mechanisms (next slides).", {}),
    (f"A depth-3 decision tree on the rest finds two more: usage falling on a handset older than 300 days "
     f"({pl['Usage falling, handset > 300d']['of_churners']}) and overage on such handsets "
     f"({pl['Paying overage, handset > 300d']['of_churners']}).", {}),
    (f"{N['unexplained']} of churners show no warning in usage or billing: newer handsets, stable usage, many in their "
     "first year. To explain them, request exit reasons, porting requests, contract end dates and payment history.", {}),
], x=0.62, y=0.70, dy=0.11, fs=11, wrap=40)
takeaway(fig, "Two thirds of churn has a nameable, targetable cause; the last third needs data Company A already collects.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 6 — Renewal cliff vs device decay ----------------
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
    ("A handset offer only pays where the customer is valuable and the handset is old (break-even on slide 9).", {"fw": "bold"}),
], x=0.66, y=0.78, dy=0.115, fs=11.5, wrap=38)
takeaway(fig, "Handset age is a signal to target, not a reason to subsidize every old phone.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 7 — What does not drive churn ----------------
fig = new_page(pdf, "What does not drive churn matters as much as what does", kicker="Insight 3")
add_image(fig, os.path.join(FIG, "slides", "ins_drivers_vs_not.png"), 0.03, 0.80, 0.58, 0.58)
bullets(fig, [
    (f"Network quality, overage charges and care calls do not separate churn on their own: {N['flat_range']} in every cut. "
     "Fixing the network will not fix retention.", {}),
    ("Overage matters only in combination: among customers with handsets older than 300 days and stable usage, those "
     "paying overage churn ~8 points more, so a plan right-sizing offer targets them.", {}),
    (f"Near-zero usage (under 10 min/month, {N['low_use_share']} of the base) churns at {N['low_use']}: "
     "a cheap-to-detect disengagement signal.", {}),
    ("Revenue does not protect a customer: the top revenue quartile churns like the average.", {}),
], x=0.64, y=0.79, dy=0.085, fs=10.5, wrap=40)
takeaway(fig, "Do not spend the retention budget on network fixes; watch usage collapse and overage on aging handsets.")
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

# ---------------- Slide 10 — Model and ranking ----------------
fig = new_page(pdf, f"Model: AUC {N['auc']}, stable on newer customers and well calibrated", kicker="Modeling")
add_image(fig, os.path.join(FIG, "slides", "val_calibration_ranking.png"), 0.025, 0.80, 0.56, 0.62)
bullets(fig, [
    (f"5 models, same split: XGBoost [7] {N['auc']} (95% CI {N['auc_ci']}), LightGBM {N['auc_lgbm']}, Random Forest "
     f"{N['auc_rf']}, logistic regression {N['auc_lr']}, baseline 0.500; public benchmark 0.691 [9]. A tuned blend "
     f"({N['blend_auc']}) stays inside the CI: ~0.70 is the data's ceiling.", {}),
    (f"Newer customers: no dates exist, so train on the oldest 70% of customer IDs and test on the newest 30% "
     f"(median tenure {N['cohort_months']} vs {N['random_months']} months): AUC {N['auc_cohort']}, no degradation.", {}),
    (f"Calibration: Brier {N['brier']} vs 0.250 for the base rate; calibration error {N['ece']} ({N['ece_new']} on "
     "the newest cohort), so probabilities can feed the expected-profit rule.", {}),
    (f"Top 10%: on the balanced sample precision {N['prec10_s']}, recall {N['rec10_s']}, lift {N['lift10_s']}; "
     f"in a real base with 6.1% churn precision {N['prec10_r']} (who is contacted), recall {N['rec10_r']} "
     f"(share of all churners reached), lift {N['lift10_r']}.", {}),
    (f"AUC 0.5 is a coin flip, 1.0 perfect. SMOTE before the split inflates this data to AUC {N['smote_auc']} "
     f"vs an honest {N['honest_auc']} [11].", {}),
], x=0.605, y=0.81, dy=0.062, fs=10, wrap=50)
takeaway(fig, "The model ranks well, keeps working on newer customers and gives probabilities the economics can trust.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 11 — Drivers (SHAP) ----------------
fig = new_page(pdf, "Ten everyday variables carry almost all of the ranking", kicker="Modeling")
add_image(fig, os.path.join(FIG, "slides", "shap_importance.png"), 0.03, 0.80, 0.50, 0.62)
bullets(fig, [
    ("What moves the score most (SHAP [8]): " + ", ".join(N['shap_plain']) + ".", {}),
    (f"A model with only the 10 strongest variables reaches AUC {N['k10_auc']} vs {N['full_cv_auc']} with all {N['n_features']} "
     f"({N['k10_share']} of it), and almost the same top-decile precision: {N['k10_top']} vs {N['full_top']} (5-fold CV).", {}),
    (f"The same {N['k10_stable']} variables are selected in every fold: handset, tenure, usage trend and plan data "
     "that any operator already has in billing.", {}),
    (f"Extra contract-cycle features add nothing ({N['cycle_delta']} AUC): the model already sees the renewal cliff.", {}),
], x=0.56, y=0.78, dy=0.105, fs=11.5, wrap=50)
takeaway(fig, "Company A can start with a 10-variable scorecard; no data-science platform is needed for the pilot.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 12 — Proposal ----------------
fig = new_page(pdf, "What to do: one offer per mechanism, sent only when it pays", kicker="Business proposal")
bullets(fig, [
    ("Rule: contact customer i only if EP = Δp × 12-month margin − (acceptance × offer cost + contact cost) > 0 [2, 3].", {"fw": "bold"}),
    ("Δp = P(retained | offer) − P(retained | no offer) = uplift × churn probability (uplift 15% credits, 20% handset). "
     "Acceptance (30% / 20%) is paid for every taker, churner or not. Totals for 100k customers at 6.1% churn.", {}),
], y=0.81, dy=0.055, fs=11, wrap=118)
order = ["Renewal window (months 11-13)", "Near-zero usage", "Aged handset (> 540d)", "Usage falling, handset > 300d",
         "Paying overage, handset > 300d", "No clear mechanism"]
rows = []
for name in order:
    r = pl[name]
    rows.append((name.replace("months 11-13", "months 11–13"), r['of_churners'], r['adj61'], r['offer'],
                 r['contact61'], r['retained61'], r['net61'] + " (" + r['roi61'] + ")"))
table(fig, 0.055, 0.645, [(0.055, "Segment"), (0.33, "Churners"), (0.41, "Churn @6.1%"), (0.51, "Offer"),
                         (0.68, "Contacted"), (0.77, "Kept/month"), (0.86, "Net (ROI)")], rows, fs=10, row_h=0.054)
fig.text(0.055, 0.235, "\n".join(textwrap.wrap(
    f"Total: ~{N['eff_contacted61']} contacts and ~{N['eff_retained61']} customers kept per month per 100k, "
    f"+{N['play_total61']} net per 30 days at 6.1% churn (+{N['play_total30']} at 3.0%). Uplift and acceptance are "
    "assumptions: the pilot measures both.", 125)), fontsize=11, color=INK, ha="left", va="top", fontweight="bold")
takeaway(fig, "Six segments, five offers, one rule: contact only when the expected profit is positive.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 13 — How much ----------------
fig = new_page(pdf, "How much: the playbook pays, but cutting churn needs offers that work", kicker="Expected impact")
add_image(fig, os.path.join(FIG, "slides", "ins_effect_curve.png"), 0.03, 0.80, 0.56, 0.50)
x_ = badge(fig, 0.62, 0.81, f"−{N['eff_rel61']} churn today", fs=13)
badge(fig, x_ + 0.012, 0.81, f"−10% needs {N['succ_for_10']}", fs=13)
bullets(fig, [
    (f"With today's assumptions (uplift 15% credits / 20% handset; acceptance 30% / 20%) the playbook keeps ~{N['eff_retained61']} customers "
     f"a month per 100k: churn 6.10% → {N['eff_after61']} (−{N['eff_rel61']}), at {N['eff_cpr61']} per customer kept.", {}),
    (f"Uplift is the lever: −5% of churn needs offers that keep ~{N['succ_for_5']} of would-be churners, −10% ~{N['succ_for_10']}.", {}),
    (f"A fixed top-10% campaign with a $40 offer looks like +{N['asis_net']} on the balanced sample but loses "
     f"money at real churn ({N['hi_net']} per 30 days at 6.1%, {N['mid_net']} at 3.0% [6]): targeting by expected profit is what makes it pay.", {}),
], x=0.62, y=0.70, dy=0.11, fs=11, wrap=40)
takeaway(fig, f"Target for the pilot: an uplift of ~{N['succ_for_10']} (churn in offer vs control group) would cut churn by 10%.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 14 — How ----------------
fig = new_page(pdf, "How: a 90-day pilot, a monitored monthly cycle and its price", kicker="Roadmap, MLOps and quotation")
steps = [("Weeks 1–4", "Scorecard live; offers, costs and channels agreed; exit reasons and porting data collected"),
         ("Weeks 5–12", f"Offer vs no-contact control (~{N['n4']} per arm); churn measured 31–60 days later"),
         ("Week 13", "Scale offers with uplift > 0 and ROI > 0; stop the rest; re-estimate real churn"),
         ("Monthly", "Score → select (EP > 0) → offer → measure vs control → retrain quarterly")]
for i, (t, d) in enumerate(steps):
    x0 = 0.055 + i * 0.2245
    fig.patches.append(FancyBboxPatch((x0, 0.665), 0.212, 0.135, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=PANEL, edgecolor=EDGE, linewidth=1.2))
    fig.text(x0 + 0.01, 0.785, t, fontsize=11, color=ACCENT, fontweight="bold", ha="left", va="top")
    for j, ln in enumerate(textwrap.wrap(d, 40)):
        fig.text(x0 + 0.01, 0.752 - j * 0.026, ln, fontsize=9.5, color=INK, ha="left", va="top")
import pandas as _pd
plan = _pd.read_csv(os.path.join(ROOT, "outputs", "metrics", "monitoring_plan.csv"))
fig.text(0.055, 0.635, "Monitoring (MLOps)", fontsize=11.5, color=ACCENT, fontweight="bold", ha="left", va="top")
fig.text(0.21, 0.632, f"Drill on the newest cohort: score PSI {N['psi_score']} and {N['psi_major']} variables with major drift, "
         f"yet AUC held at {N['auc_cohort']}: drift and performance are monitored separately.",
         fontsize=9, color=GREY, ha="left", va="top", style="italic")
yy = 0.60
fig.text(0.205, yy + 0.002, "What is measured (monthly)", fontsize=9, color=GREY, fontweight="bold", ha="left", va="top")
fig.text(0.585, yy + 0.002, "Alert → action", fontsize=9, color=GREY, fontweight="bold", ha="left", va="top")
yy -= 0.03
for _, r in plan.iterrows():
    fig.text(0.055, yy, r["component"], fontsize=10, color=INK, fontweight="bold", ha="left", va="top")
    fig.text(0.205, yy, r["slide_measure"], fontsize=10, color=INK, ha="left", va="top")
    fig.text(0.585, yy, r["slide_rule"], fontsize=10, color=RED, ha="left", va="top")
    yy -= 0.032
monthly_fee = 4000
fee_share = monthly_fee / N['eff_net61_raw']
fig.text(0.055, 0.31, "Quotation", fontsize=11.5, color=ORANGE, fontweight="bold", ha="left", va="top")
rbox(fig, 0.15, 0.32, 0.385, 0.155, None, [
    "90-day pilot: scorecard, offer design, A/B set-up, readout and recommendation — $20,000 one-off",
], wrap=55, fs=10, title_color=ORANGE, edge="#f4b183")
rbox(fig, 0.555, 0.32, 0.39, 0.155, None, [
    f"Monthly service: scoring, selection list, control-group measurement, monitoring above, quarterly retraining — "
    f"${monthly_fee:,}/month (~{fee_share:.0%} of the expected net value at 6.1% churn)",
], wrap=56, fs=10, title_color=ORANGE, edge="#f4b183")
takeaway(fig, "Approve the 90-day pilot: it measures uplift and acceptance before scaling, with drift alerts from day one.")
pdf.savefig(fig); plt.close(fig)

# ---------------- Slide 15 — References ----------------
fig = new_page(pdf, "References", kicker="Appendix")
refs = [
    "Ascarza, E. (2018). Retention Futility: Targeting High-Risk Customers Might be Ineffective. Journal of Marketing Research, 55(1).",
    "Lemmens, A. & Gupta, S. (2020). Managing Churn to Maximize Profits. Marketing Science, 39(5).",
    "Bahnsen, A. et al. (2015). Example-Dependent Cost-Sensitive Logistic Regression for Credit Scoring. CIKM.",
    "Gartner, via GSMA (2025). Rethinking Mobile Phones — smartphone replacement cycle ~4.2 years.",
    "Trustonic (2026). MWC whitepaper on device financing — 48% of executives cite retention as its #1 benefit.",
    "América Móvil (2025). Q2-2025 results — monthly churn between 2.6% and 6.1% across its markets (TelecomLead).",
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
pdf.savefig(fig); plt.close(fig)

pdf.close()
size_mb = os.path.getsize(OUT) / 1e6
print(f"Slides written: {OUT}  pages={PAGE[0]}  size={size_mb:.2f} MB")
