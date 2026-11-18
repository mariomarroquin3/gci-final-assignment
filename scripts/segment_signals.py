"""Churn rate by business segment - the numbers quoted in the deck and PROPOSAL.md.
Entrada: data/processed/merged_raw.parquet
Salida: outputs/metrics/segment_signals.csv (signal, segment, n, share_of_base, churn_rate)

Rates are on the balanced sample (49.6% churn), so only the *relative* differences between
segments are meaningful, not the absolute levels.
"""
import pandas as pd

from common import MET, load_raw

raw = load_raw()
rows = []


def add(signal, segment, mask):
    sub = raw[mask]
    rows.append({"signal": signal, "segment": segment, "n": len(sub),
                 "share_of_base": round(len(sub) / len(raw), 4), "churn_rate": round(sub["churn"].mean(), 4)})


# 1. Device age within long-tenure customers (24+ months)
long_t = raw["months"] >= 24
add("device_age_tenure24+", "eqpdays > 530", long_t & (raw["eqpdays"] > 530))
add("device_age_tenure24+", "eqpdays <= 530", long_t & (raw["eqpdays"] <= 530))
q1, q3 = raw["eqpdays"].quantile(0.25), raw["eqpdays"].quantile(0.75)
add("device_age_tenure24+", f"newest quartile (eqpdays <= {q1:.0f})", long_t & (raw["eqpdays"] <= q1))
add("device_age_tenure24+", f"oldest quartile (eqpdays > {q3:.0f})", long_t & (raw["eqpdays"] > q3))

# 2. Device age outside the 11-13 month renewal window (so tenure does not drive the comparison)
outside = ~raw["months"].between(11, 13)
add("device_age_outside_renewal", "eqpdays > 540", outside & (raw["eqpdays"] > 540))
add("device_age_outside_renewal", "eqpdays <= 540", outside & (raw["eqpdays"] <= 540))

# 3. Tenure profile
for m in range(6, 15):
    add("tenure_months", str(m), raw["months"] == m)
add("tenure_window", "months 6-10", raw["months"].between(6, 10))
add("tenure_window", "months 11-13", raw["months"].between(11, 13))

# 4. Near-zero usage
add("usage", "mou_Mean < 10", raw["mou_Mean"] < 10)
add("usage", "mou_Mean >= 10", raw["mou_Mean"] >= 10)

# 5. Signals that do NOT separate churn: quartiles of dropped/blocked calls, overage, care calls
q = pd.qcut(raw["drop_blk_Mean"], 4, duplicates="drop")
for iv in q.cat.categories:
    add("drop_blk_quartile", str(iv), q == iv)
add("overage", "ovrrev_Mean > 0", raw["ovrrev_Mean"] > 0)
add("overage", "ovrrev_Mean == 0", raw["ovrrev_Mean"] == 0)
add("care_calls", "custcare_Mean > 0", raw["custcare_Mean"] > 0)
add("care_calls", "custcare_Mean == 0", raw["custcare_Mean"] == 0)
q = pd.qcut(raw["rev_Mean"], 4, duplicates="drop")
for iv in q.cat.categories:
    add("rev_quartile", str(iv), q == iv)

out = pd.DataFrame(rows)
out.to_csv(MET / "segment_signals.csv", index=False)
print(out.to_string(index=False))
