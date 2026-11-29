"""LV incomer of Package B on a strong feeder (B2 at the 433 V base): grading against the feeder relays and the
series regulator's short-time rating (final report T62, Milestone 7 v8 line N08).

Inputs
  results/protection_study_B2_433.json   maximum bus fault (protection_study.py with PROT_U0=250)
  Feeder relay settings, B2 grid group   low-set 550 A, 0.3 s definite time, high-set 9 kA instantaneous
                                         (Protection_Design_Route3.md section 5, report Table 8)
  Regulator                              LVRSys 910 A (630 kVA system), 15 kA for 1 s (A. Eberle 2024)
  Incomer release                        ABB Ekip Dip LS/I (ABB, n.d., Ekip Dip overview 1SDC210100D0203):
                                         L: I1 = 0.4...1 x In in 0.04 steps, t1 at 3 x I1 = 12-36 s, t = k/I^2
                                         S: I2 up to 10 x In, t2 = 0.1-0.2 s, t = k
Chosen settings on an XT6S 1000 (In 1,000 A): I1 0.68 x In (680 A, above the 667 A full load of 500 kVA at 433 V),
t1 12 s at 3 x I1, I2 10 x In = 10 kA, t2 0.2 s.

Checks
  1. S pickup above the feeder high-set, so a feeder fault that reaches it has already tripped its feeder at once.
  2. L curve slower than the feeder low-set (plus a 0.2 s grading margin) at every current up to the high-set.
  3. L and S clear every bus fault within the regulator's I^2t of 15 kA for 1 s.
Output: results/incomer_check_B2_433.json
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "results" / "protection_study_B2_433.json").read_text())
BUS = max(nd["ik3_max_A"] for v in P["feeder_nodes"].values() for nd in v)

FEEDER_LOW_A, FEEDER_LOW_S, FEEDER_HIGH_A = 550.0, 0.3, 9000.0
REG_I2T = 15000.0 ** 2 * 1.0
IN, I1, T1_AT_3, I2, T2 = 1000.0, 0.68, 12.0, 10.0, 0.2
FULL_LOAD = 500e3 / (3 ** 0.5 * 433.0)
BREAKER_OPEN = 0.05     # added to a trip time: ABB Tmax T4-T6 shunt-release opening time 15 ms (ABB SACE 2016, 1SDC210015D0208), so conservative
MARGIN = 0.2            # IEEE 242-2001 Table 15-3 minimum CTI, static relay downstream of an LV breaker: 0.20 s (Durand 2015, IEEE Houston seminar)

i1 = I1 * IN
k_l = T1_AT_3 * (3 * i1) ** 2          # L: t = k/I^2


def t_incomer(i):
    t = []
    if i > 1.05 * i1:
        t.append(k_l / i ** 2)
    if i >= I2 * IN:
        t.append(T2)
    return min(t) if t else float("inf")


grid = [FEEDER_LOW_A * 1.2 + j * 10.0 for j in range(int((BUS - FEEDER_LOW_A * 1.2) / 10.0) + 1)] + [BUS]
# 2. selectivity below the feeder high-set: incomer must wait for the low-set
sel = [(i, t_incomer(i)) for i in grid if i < FEEDER_HIGH_A]
worst_sel = min(t - (FEEDER_LOW_S + BREAKER_OPEN) for i, t in sel)
# 3. regulator I^2t for a bus fault at any current up to the maximum
reg = [(i, i ** 2 * (t_incomer(i) + BREAKER_OPEN) / REG_I2T) for i in grid if i > 1.05 * i1]
worst_reg = max(r for i, r in reg)
out = {
    "bus_fault_max_A": BUS, "full_load_A": FULL_LOAD,
    "settings": {"In_A": IN, "I1_A": i1, "t1_at_3xI1_s": T1_AT_3, "I2_A": I2 * IN, "t2_s": T2},
    "check_s_above_high_set": I2 * IN > FEEDER_HIGH_A,
    "check_i1_above_full_load": i1 > FULL_LOAD,
    "l_time_at_high_set_s": t_incomer(FEEDER_HIGH_A * 0.999),
    "grading_margin_min_s": worst_sel, "grading_ok": worst_sel >= MARGIN,
    "bus_fault_clear_s": t_incomer(BUS) + BREAKER_OPEN, "regulator_allowed_s": REG_I2T / BUS ** 2,
    "regulator_i2t_share_max": worst_reg, "regulator_ok": worst_reg < 1.0,
    "l_i2t_A2s": k_l, "regulator_i2t_A2s": REG_I2T,
}
(HERE / "results" / "incomer_check_B2_433.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, v)
assert out["check_s_above_high_set"] and out["check_i1_above_full_load"] and out["grading_ok"] and out["regulator_ok"]
