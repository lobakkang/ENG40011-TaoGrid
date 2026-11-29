"""Regulator fallback when the station link is lost: four rules compared on outages of a few hours (T60 follow-up).

Written 15 November 2026. The report (Table 7, Section 4.12) lets the regulator fall back to its own line-drop control
when the community link is lost, and T60 runs a whole year with the link lost and every home on PV. The demonstration
build instead holds the regulator step, and a one-afternoon test of that build with PV on half the homes was worse with
line-drop control. This study compares the rules on the design itself:

  ldc      the regulator's own line-drop control (no_comms_study.ldc_vw, 0.08 ohm, as T60)
  hold     the regulator keeps the step it had when the link was lost
  return   the step is held for 30 minutes, then moves one 2.5 % step every 15 minutes towards the middle step
  neutral  the regulator goes to its middle step at once

For every day of the year and each outage start hour, the link is lost for DUR hours. Before the outage the network is
run by the final network-adaptive controller (the FV1 runs of lite.py: every home a voltage node, sensitivities learned
in 7 days with 0.5 V of noise), which gives the regulator step at the moment of loss. During the outage every inverter
falls back to its share of the binding rating plus its own Volt-Watt curve (246-252 V), as in T60, and the regulator
follows the rule. Results are judged on the true voltages and loadings of every home and conductor.

With --zero the inverters fall back to zero export instead (each home's PV limited to its own load), the rule of a
silent inverter on Package A (T64), and the rules are labelled zero_<rule> (written 15 November 2026 evening, after the
first comparison showed that no regulator rule alone keeps the weak network in band with uneven uptake).

Usage: python link_fallback.py B1 --adopt 0.5 --seed 1 [--kw 16] [--starts 8 11 14 17] [--dur 4] [--days 365]
       [--zero] [--rules ldc return] [--out results/lite/LF_B1_16_half1.jsonl]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hp  # noqa: E402,F401
import lite  # noqa: E402
import learn_s  # noqa: E402

ex, ts, M = lite.ex, lite.ts, lite.M
sys.path.insert(0, str(M / "Tier1_Validation"))
import no_comms_study as nc  # noqa: E402

RULES = ("ldc", "hold", "return", "neutral")
STEP = 0.025


def base_run(net, kw, adopt, seed, days):
    """The final design over the year (as FV1_<net>B_<kw>_<uptake>_L): returns inputs, results and regulator steps."""
    ts.NETWORK = M / "Baselines" / "networks" / f"{net}.json"
    ex.STATE["tan"] = 0.0
    cfg = ts.load_network(kw)
    cfg["source_line_V"] = ex.V433
    p, q, pv_all, dur, ph, _ = ts.year_inputs(cfg, 2025, kw)
    dur = np.asarray(dur, float)
    if days < 365:
        n = int(round(len(p) * days / 365))
        p, q, pv_all, dur = p[:n], q[:n], pv_all[:n], dur[:n]
    ex.STATE["ph"] = ph
    feeder, heads, grp = lite.feeder_groups(cfg, ph)
    pv = pv_all
    if adopt < 1:
        has = np.zeros(70, bool)
        has[np.random.default_rng(seed).choice(70, int(round(70 * adopt)), replace=False)] = True
        pv = pv_all * has[None, :]
    rng = lite.RNG["reg_l1t"]
    S, _ = learn_s.learned(cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93 if rng else 1.0, seed=seed)
    lite.QUIET_STUCK, lite.ENV_MARGIN = True, 0.5
    r, k = lite.chunked(cfg, p, q, pv, ph, grp=grp, feeder=feeder, heads=heads, metered=np.arange(70), report=False,
                        rng=rng, margin=0.0, S=S, rho=0.0, headexact=True, guard="pred", sest=None, vwlocal=None)
    return cfg, p, q, pv, dur, ph, r, k


def ldc_vw_target(cfg, p, q, pv, ph, ldc_z, target):
    """no_comms_study.ldc_vw with the line-drop target voltage as a setting instead of the middle of the band."""
    vmin, vmax = nc.t1.VMIN, nc.t1.VMAX
    nc.t1.VMIN, nc.t1.VMAX = target - (vmax - vmin) / 2, target + (vmax - vmin) / 2
    try:
        v_settle = nc.t1.vw_settle

        def vw(fun, f, lo, hi):                    # Volt-Watt keeps the real 246-252 V curve
            return v_settle(fun, f, vmax - 6.0, vmax)
        nc.t1.vw_settle = vw
        return nc.ldc_vw(cfg, p, q, pv, ph, ldc_z)
    finally:
        nc.t1.VMIN, nc.t1.VMAX = vmin, vmax
        nc.t1.vw_settle = v_settle


def rule_steps(rule, k0, nstep):
    """Regulator steps during each outage (windows x steps x phases) for the rules that do not measure anything."""
    if rule == "hold":
        return np.repeat(k0[:, None, :], nstep, axis=1)
    if rule == "neutral":
        return np.ones((len(k0), nstep, 3))
    out = np.empty((len(k0), nstep, 3))
    for j in range(nstep):                       # held for two 15-minute steps, then one step per 15 minutes
        move = STEP * max(0, j - 1)
        out[:, j, :] = np.where(k0 < 1, np.minimum(k0 + move, 1.0), np.maximum(k0 - move, 1.0))
    return out


def judge(r, v, dur):
    viol_uv = (v < ts.VMIN - 1e-8).any(axis=1)
    viol_ov = (v > ts.VMAX + 1e-8).any(axis=1)
    over = ~(r["status"]["phase_capacity_ok"] & r["status"]["transformer_ok"])
    return {"uv_h": float((viol_uv * dur).sum()), "ov_h": float((viol_ov * dur).sum()), "overload_h": float((over * dur).sum()),
            "vmin_V": round(float(v.min()), 2), "vmax_V": round(float(v.max()), 2)}


def outages(cfg, p, q, pv, dur, ph, k_base, start_h, dur_h, rule, cap, zero=False, ldc_z=0.08, target=None, spread=None):
    steps_day = int(round(24 / dur[0]))
    nstep = int(round(dur_h / dur[0]))
    days = len(p) // steps_day
    idx0 = np.arange(days) * steps_day + int(round(start_h / dur[0]))
    idx0 = idx0[idx0 + nstep <= len(p)]
    W = (idx0[:, None] + np.arange(nstep)[None, :]).ravel()
    pvw = np.minimum(pv[W], cap[None, :])
    if zero:                                     # zero export: PV covers at most the home's own load
        pvw = np.minimum(pvw, np.maximum(p[W][:, np.arange(pv.shape[1]), ph], 0.0))
    if rule == "ldc":
        r, used, kk = (nc.ldc_vw(cfg, p[W], q[W], pvw, ph, ldc_z) if target is None
                       else ldc_vw_target(cfg, p[W], q[W], pvw, ph, ldc_z, target))
        if spread is not None:                   # phases at most `spread` above the lowest phase (link_fallback_year.py)
            kk = np.minimum(kk, kk.min(axis=1, keepdims=True) + spread + 1e-9)
            r = ts.run(cfg, p[W], q[W], used, kk)
    else:
        kk = rule_steps(rule, k_base[idx0], nstep).reshape(-1, 3)
        frac = np.ones_like(pvw)
        day = np.flatnonzero(pvw.max(axis=1) > 0)
        if len(day):
            frac[day] = ts.vw_settle(lambda rows, f: ts.house_v(ts.run(cfg, p[W][day[rows]], q[W][day[rows]], pvw[day[rows]] * f,
                                                                       kk[day[rows]]), ph),
                                     frac[day], ts.VMAX - 6.0, ts.VMAX)
        r = ts.run(cfg, p[W], q[W], pvw * frac, kk)
        used = pvw * frac
    v = ts.house_v(r, ph)
    out = judge(r, v, dur[W])
    viol = ((v < ts.VMIN - 1e-8) | (v > ts.VMAX + 1e-8)).any(axis=1).reshape(len(idx0), nstep).any(axis=1)
    out.update({"windows": int(len(idx0)), "windows_with_violation": int(viol.sum()),
                "pv_delivered_MWh": round(float((used.sum(axis=1) * dur[W]).sum() / 1e6), 2),
                "k_min": round(float(kk.min()), 3), "k_max": round(float(kk.max()), 3)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--kw", type=float, default=16)
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--starts", nargs="+", type=float, default=[8, 11, 14, 17])
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--out")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--ldcz", type=float, default=0.08, help="line-drop compensation impedance, ohm")
    ap.add_argument("--target", type=float, help="line-drop target voltage, V (default the middle of 216-252 V)")
    ap.add_argument("--spread", type=float, help="largest step difference between phases under line-drop control")
    ap.add_argument("--rules", nargs="+", default=list(RULES))
    a = ap.parse_args()
    tag = f"{'LFZ' if a.zero else 'LF'}_{a.net}_{a.kw:g}_{'all0' if a.adopt >= 1 else f'half{a.seed}'}"
    out = Path(a.out) if a.out else HERE / "results" / "lite" / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg, p, q, pv, dur, ph, r, k = base_run(a.net, a.kw, a.adopt, a.seed, a.days)
    m = ts.metrics(r, pv, None, dur, ph)
    base = {"net": a.net, "kw": a.kw, "adopt": a.adopt, "seed": a.seed, "days": a.days, "rule": "link_up",
            "uv_h": m["uv_community_h"], "ov_h": m["ov_community_h"],
            "overload_h": m["phase_overload_h"] + m["transformer_overload_h"], "pv_delivered_MWh": m["pv_delivered_MWh"],
            "k_min": float(k.min()), "k_max": float(k.max()), "runtime_s": round(time.time() - t0, 1)}
    print(json.dumps(base), flush=True)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(base) + "\n")
    cap = lite.static_share(cfg, ph)
    for start in a.starts:
        # the network-adaptive controller in the same windows, for reference (link up)
        steps_day = int(round(24 / dur[0])); nstep = int(round(a.dur / dur[0]))
        idx0 = np.arange(len(p) // steps_day) * steps_day + int(round(start / dur[0]))
        idx0 = idx0[idx0 + nstep <= len(p)]
        W = (idx0[:, None] + np.arange(nstep)[None, :]).ravel()
        vref = ts.house_v({x: r[x][W] for x in ("house_voltage_RMS",)}, ph) if "house_voltage_RMS" in r else None
        for rule in a.rules:
            t1 = time.time()
            row = {"net": a.net, "kw": a.kw, "adopt": a.adopt, "seed": a.seed, "days": a.days, "start_h": start, "dur_h": a.dur,
                   "rule": ("zero_" if a.zero else "") + rule + (f"{100 * a.ldcz:.0f}" if rule == "ldc" and abs(a.ldcz - 0.08) > 1e-9 else "")
                   + ("s" if rule == "ldc" and a.spread is not None else ""), **outages(cfg, p, q, pv, dur, ph, k, start, a.dur, rule, cap, a.zero, a.ldcz, a.target, a.spread), "ldc_z": a.ldcz,
                   "ldc_spread": a.spread,
                   "ldc_target_V": a.target,
                   "runtime_s": round(time.time() - t1, 1)}
            if vref is not None:
                row["ref_uv_h"] = float(((vref < ts.VMIN - 1e-8).any(axis=1) * dur[W]).sum())
                row["ref_ov_h"] = float(((vref > ts.VMAX + 1e-8).any(axis=1) * dur[W]).sum())
            print(json.dumps(row), flush=True)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
