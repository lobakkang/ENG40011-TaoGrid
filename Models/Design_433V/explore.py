"""Design exploration on the 433 V baselines (stage 1 of Research/Baseline_433V_Rerun_Plan.md).

SEB's approved distribution transformers are 11/0.433 kV (SEB Distribution Approved Product List), so at the
nominal tap and 11 kV the LV no-load voltage is 433 V line (250.0 V phase). The baselines used 415 V. This script
compares candidate measures on both networks at 433 V, alone and combined:

  tap    off-circuit tap lowered by 0, 1 or 2 steps of 2.5 %: source 433, 433/1.025, 433/1.05 V
  pf     inverter reactive absorption while exporting, fixed power factor 1.0 / 0.95 / 0.90 / 0.85 lagging
         (the NEM form allows 0.85 lagging or above at the connection point). Q = P_pv x tan(acos(pf)), added to
         the home's load on its own phase. Inverter apparent power stays within the AC rating because the 15-min
         PV output peaks at 0.80 kW per kWp (0.80 / 0.85 = 0.94).
  ctrl   none           existing control (inverters at full output)
         reg            series regulator only, +/-10 %, per phase, set from the measured home voltages (no curtailment)
         l1t            coordinated export limits only (Tier 1a)
         reg_l1t        regulator plus export limits (Tier 1b)
         oltc, oltc_l1t one common ratio for the three phases (on-load tap-changing transformer), alone or with limits
         ldc            commercial regulator in line-drop compensation, no home measurements, best impedance kept
         vw             inverter Volt-Watt alone (100 % at 246 V, 0 % at 252 V), no communication
         ldc_vw         commercial regulator in line-drop compensation plus inverter Volt-Watt, no communication
         reg_vw         regulator set from the measured voltage of every home (a regulator with remote sensors) plus
                        inverter Volt-Watt, no export limits sent to the homes
Voltage band 216-252 V (NEM: 240 V +5 %/-10 %), thermal caps 98 % of conductor and transformer ratings.

  adopt  share of homes with PV (--adopt 0.5 --seeds 1 2 3: a random half, drawn as in lite.py), 1.0 by default
  mv     medium-voltage factor on the source (--mvs 0.95 1.05 for the 11 kV +/-5 % sensitivity), 1.0 by default

Usage: python explore.py B2 hosting|control [--years 2025] [--mvs 1.0] [--out results/explore_<net>_<phase>.jsonl]
  hosting   ctrl none and reg, PV 0.5-16 kWp, every tap and pf: zero-violation hosting without curtailment
  control   ctrl l1t and reg_l1t, PV 4/8/12/16 kWp, every tap and pf: delivered PV and curtailment
Appends rows and skips rows already present (resumable).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(HERE))
import hp  # noqa: E402,F401
sys.path.insert(0, str(M / "Tier1_Validation")); sys.path.insert(0, str(M / "Tier1_Validation" / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402
import no_comms_study  # noqa: E402,F401  adds the mode ldc_vw to ts.simulate

V433 = 433.0
TAPS = {0: V433, 1: V433 / 1.025, 2: V433 / 1.05}
PFS = (1.0, 0.95, 0.90, 0.85)          # pf 0.0 in --pfs selects Volt-Var instead of a fixed power factor
TAN_NEM = float(np.tan(np.arccos(0.85)))   # largest absorption the NEM form allows (0.85 lagging)
VV1, VV2 = 246.0, 250.0                  # Volt-Var: no absorption at or below VV1, full (TAN_NEM x P) at VV2
_run = ts.run
_regulate = ts.regulate
STATE = {"tan": 0.0, "ph": None, "vv": False, "ganged": False, "vv_iter": [0, 0]}


def run_with_q(cfg, p, q, pv, k=None):
    """ts.run with inverter reactive absorption (only the 70 homes).

    Fixed power factor: Q = P_pv x tan(acos(pf)). Volt-Var: Q = P_pv x TAN_NEM x clip((V - VV1) / (VV2 - VV1), 0, 1)
    on the home's own voltage, solved by damped fixed-point iteration (absorption lowers the voltage, so it settles)."""
    n = min(70, pv.shape[1])
    idx = np.arange(n)
    if STATE["vv"]:
        phs = STATE["ph"][:n]
        qcap = pv[:, :n] * TAN_NEM
        qf = np.zeros_like(qcap)
        for it in range(12):
            qq = q.copy(); qq[:, idx, phs] += qf
            r = _run(cfg, p, qq, pv, k)
            v = r["house_voltage_RMS"][:, idx, phs]
            target = np.clip((v - VV1) / (VV2 - VV1), 0.0, 1.0) * qcap
            STATE["vv_iter"][0] += 1
            if np.max(np.abs(target - qf), initial=0.0) < 5.0:      # within 5 var at every home
                break
            qf = 0.5 * qf + 0.5 * target
        else:
            STATE["vv_iter"][1] += 1
        return r
    if STATE["tan"] > 0:
        q = q.copy()
        q[:, idx, STATE["ph"][:n]] += pv[:, :n] * STATE["tan"]
    return _run(cfg, p, q, pv, k)


def regulate_any(vh, ph, k_prev, rng, margin=1.0, protect="upper"):
    """Per-phase regulator (tier1_study.regulate), or one common ratio for all three phases (on-load tap-changing
    transformer) when STATE['ganged'] is set: the ratio must fit the homes of every phase."""
    if not STATE["ganged"]:
        return _regulate(vh, ph, k_prev, rng, margin, protect)
    his, los = [], []
    for a in range(3):
        m = ph == a
        his.append((ts.VMAX - margin) / (vh[:, m].max(axis=1) / k_prev[:, a]))
        los.append((ts.VMIN + margin) / (vh[:, m].min(axis=1) / k_prev[:, a]))
    hi, lo = np.min(his, axis=0), np.max(los, axis=0)
    fallback = hi if protect == "upper" else lo
    kk = np.clip(np.where(hi >= lo, np.clip(1.0, lo, hi), fallback), 1 - rng, 1 + rng)
    return np.repeat(kk[:, None], 3, axis=1)


def reg_vw(cfg, p, q, pv, ph, rng=0.10):
    """Regulator from the home voltages and local Volt-Watt (246-252 V), iterated to a joint operating point."""
    k = np.ones((len(p), 3))
    frac = np.ones_like(pv)
    day = np.flatnonzero(pv.max(axis=1) > 0)
    for outer in range(4):
        r = ts.run(cfg, p, q, pv * frac, k)
        k = ts.regulate(ts.house_v(r, ph), ph, k, rng, protect="lower" if outer else "upper")
        frac[day] = ts.vw_settle(lambda rows, f: ts.house_v(ts.run(cfg, p[day[rows]], q[day[rows]], pv[day[rows]] * f, k[day[rows]]), ph),
                                 frac[day], ts.VMAX - 6.0, ts.VMAX)
    return ts.run(cfg, p, q, pv * frac, k), pv * frac, k


_simulate = ts.simulate


def simulate_more(cfg, p, q, pv, ph, mode, **kw):
    if mode == "reg_vw":
        return reg_vw(cfg, p, q, pv, ph, kw.get("rng", 0.10))
    return _simulate(cfg, p, q, pv, ph, mode, **kw)


ts.simulate = simulate_more
ts.run = run_with_q          # simulate() and l1t_joint() look up run and regulate at call time
ts.regulate = regulate_any
CTRL = {"none": ("none", 0.0), "reg": ("taogrid", 0.10), "l1t": ("taogrid_l1t2", 0.0), "reg_l1t": ("taogrid_l1t2", 0.10),
        "oltc": ("taogrid", 0.10), "oltc_l1t": ("taogrid_l1t2", 0.10), "ldc": ("ldc", 0.0), "vw": ("voltwatt", 0.0),
        "ldc_vw": ("ldc_vw", 0.0), "reg_vw": ("reg_vw", 0.10)}
LDC_Z = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)   # line-drop impedance sweep, the best one kept (favourable to the competitor)
LDC_VW_Z = (0.0, 0.04, 0.08, 0.12)


def key(r):
    return (r["net"], r["phase"], r["tap"], r["pf"], r["ctrl"], r["kw"], r["year"], r.get("mv", 1.0), r.get("adopt", 1.0), r.get("seed", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net"); ap.add_argument("phase", choices=["hosting", "control"])
    ap.add_argument("--years", nargs="+", type=int, default=[2025])
    ap.add_argument("--out")
    ap.add_argument("--pfs", nargs="+", type=float, default=list(PFS))
    ap.add_argument("--taps", nargs="+", type=int, default=list(TAPS))
    ap.add_argument("--kws", nargs="+", type=float)
    ap.add_argument("--ctrls", nargs="+")
    ap.add_argument("--mvs", nargs="+", type=float, default=[1.0])
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    out = Path(a.out) if a.out else HERE / "results" / f"explore_{a.net}_{a.phase}.jsonl"
    out.parent.mkdir(exist_ok=True)
    have = {key(json.loads(l)) for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}.json"
    if a.phase == "hosting":
        kws = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10, 11, 12, 14, 16]
        ctrls = ["none", "reg"]
    else:
        kws = [8, 16, 12, 4]          # most decision-relevant sizes first
        ctrls = ["l1t", "reg_l1t"]
    if a.kws:
        kws = a.kws
    if a.ctrls:
        ctrls = a.ctrls
    for year in a.years:
        for kw, seed in [(x, y) for x in kws for y in a.seeds]:
            cfg0 = ts.load_network(kw)
            p, q, pv, dur, ph, _ = ts.year_inputs(cfg0, year, kw)
            STATE["ph"] = ph
            if a.adopt < 1:
                has = np.zeros(70, bool)
                has[np.random.default_rng(seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
                pv = pv * has[None, :]
            for tap, mv in [(t, v) for t in a.taps for v in a.mvs]:
                src = TAPS[tap] * mv
                cfg = json.loads(json.dumps(cfg0)); cfg["source_line_V"] = src
                for pf in a.pfs:
                    for ctrl in ctrls:
                        row = {"net": a.net, "phase": a.phase, "tap": tap, "source_V": round(src, 2), "pf": pf, "ctrl": ctrl,
                               "kw": kw, "year": year, "mv": mv, "adopt": a.adopt, "seed": seed}
                        if key(row) in have:
                            continue
                        STATE["vv"] = pf == 0.0
                        STATE["tan"] = float(np.tan(np.arccos(pf))) if 0 < pf < 1 else 0.0
                        STATE["ganged"] = ctrl.startswith("oltc")
                        STATE["vv_iter"] = [0, 0]
                        t0 = time.time()
                        mode, rng = CTRL[ctrl]
                        if mode in ("ldc", "ldc_vw"):
                            best = None
                            for z in (LDC_Z if mode == "ldc" else LDC_VW_Z):
                                rz, kz = ts.chunked(cfg, p, q, pv, ph, mode, ldc_z=z)
                                mz = ts.metrics(rz, pv, None, dur, ph)
                                score = (mz["ov_community_h"] + mz["uv_community_h"], -mz["pv_delivered_MWh"])
                                if best is None or score < best[0]:
                                    best = (score, z, rz, kz, mz)
                            _, z, r, k, m = best
                            row["ldc_z"] = z
                        else:
                            r, k = ts.chunked(cfg, p, q, pv, ph, mode, rng=rng)
                            m = ts.metrics(r, pv, None, dur, ph)
                        if STATE["vv"]:
                            row["vv_solves"], row["vv_unsettled"] = STATE["vv_iter"]
                        row.update({x: m[x] for x in ("vmax_V", "vmin_V", "ov_community_h", "ov_homes_ever", "uv_community_h",
                                                      "phase_overload_h", "transformer_overload_h", "max_phase_loading",
                                                      "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct", "loss_MWh")})
                        row["max_tx_loading"] = float(r["transformer_VA"].max() / cfg["transformer"]["rating_VA"])
                        e_av = (pv * dur[:, None]).sum(axis=0)
                        on = e_av > 0
                        cut = 100 * (1 - (r["pv_actual_W"] * dur[:, None]).sum(axis=0)[on] / e_av[on])
                        v_all = ts.house_v(r, ph)
                        over = v_all > ts.VMAX + 1e-8
                        row["ov_house_h_without_pv"] = float((over[:, ~on] * dur[:, None]).sum())
                        row["ov_house_h_with_pv"] = float((over[:, on] * dur[:, None]).sum())
                        row["home_curtailed_pct_min"], row["home_curtailed_pct_max"] = round(float(cut.min()), 2), round(float(cut.max()), 2)
                        row["ov_house_h"], row["uv_homes_ever"] = m["ov_house_h"], m["uv_homes_ever"]
                        row["ok"] = (m["ov_community_h"] == 0 and m["uv_community_h"] == 0 and m["phase_overload_h"] == 0
                                     and m["transformer_overload_h"] == 0)
                        row["k_min"], row["k_max"] = float(k.min()), float(k.max())
                        row["runtime_s"] = round(time.time() - t0, 1)
                        print(json.dumps({x: row[x] for x in ("net", "tap", "mv", "pf", "ctrl", "kw", "adopt", "seed", "year", "ok", "ov_community_h", "uv_community_h",
                                                              "phase_overload_h", "vmax_V", "vmin_V", "pv_delivered_MWh", "runtime_s")}), flush=True)
                        with open(out, "a", encoding="utf-8") as f:
                            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
