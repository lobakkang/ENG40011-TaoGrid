"""Tier 3 station storage on top of the FINAL controller, grid-connected daily use (T50 rerun, 28 November 2026).

Tier1_Validation/tier3_grid_use.py ran the policies on the earlier controller (tier1_study.l1t_joint). Here the base is
the final network-adaptive design as in matrix_sweep.py (lite.py --design V --K 70 --margins 0 --fix 1 --rho 0
--headexact 1 --guard pred --learn 7 --noise 0.5 --learnv 2: learned table and learned map), Package B / Tier 1 on B2
(regulator), and the Tier 3 unit (150 kVA / 233 kWh, round trip 90 %, LV bus) is added with tier3_grid_use.py's
dispatch and value rules unchanged:
  reserve  idle, held full for the island (the result equals Tier 1 alone)
  absorb   charge from the PV the controller would curtail, discharge 17:00-08:00 at most the community's net import
  peak     charge from midday export, flatten the evening import (water-filling each night)
  both     absorb, plus export into the room not needed for the day's curtailment (ideal forecast), discharge as peak
The final controller is run without the unit, the dispatch is computed from its curtailment and net load per phase,
and the controller is run again with the unit's terminals as fixed loads and injections (hd90_tier2.Aug), so every
voltage and thermal limit is still enforced. Value from published Sarawak Energy prices only, as tier3_grid_use.py.

Usage: python hd90_tier3.py --net B2 --kw 16 [--policies none reserve absorb peak both] --out x.jsonl
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hd90_tier2 as T2  # noqa: E402  (patches ts.run for fixed storage terminals)
from hd90_tier2 import lite, ts, ex, M, feeder_groups, RNG, learn_s2  # noqa: E402
sys.path.insert(0, str(M / "Tier1_Validation"))
import tier3_grid_use as t3  # noqa: E402


def station_cfg(cfg):
    cfg = copy.deepcopy(cfg)
    tpl = cfg["edges"][1]
    for a in range(3):
        new = len(cfg["edges"]) + 1
        cfg["edges"].append({"parent": 1, "child": new, "kind": "station_link", "feeder": 0, "label": f"Station storage {'ABC'[a]}",
                             "R_ohm": (np.asarray(tpl["R_ohm"]) * 0.01).tolist(), "X_ohm": (np.asarray(tpl["X_ohm"]) * 0.01).tolist(),
                             "phase_rating_A": 1e4, "neutral_qualification_A": 1e4, "length_m": 1.0})
        cfg["houses"].append({"id": f"T3{'ABC'[a]}", "node": new, "feeder": 0, "phase": "ABC"[a], "supply": "single_phase",
                              "pv": {"model": "storage", "phases": "single_phase", "phase": "ABC"[a], "AC_W": 1e6, "DC_W": 1e6, "max_phase_A": 1e4}})
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="B2")
    ap.add_argument("--pkg", default="B", choices=["A", "B"])
    ap.add_argument("--kw", type=float, default=16.0)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--policies", nargs="+", default=["none", "reserve", "absorb", "peak", "both"])
    ap.add_argument("--steps", type=int, default=0, help="first N steps only (smoke test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ctrl, pf = T2.PKG[(a.net, a.pkg)]
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}.json"
    ex.STATE["tan"] = float(np.tan(np.arccos(pf))) if pf < 1 else 0.0
    cfg = ts.load_network(a.kw); cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, times = ts.year_inputs(cfg, a.year, a.kw)
    if a.steps:
        p, q, pv, dur, times = p[:a.steps], q[:a.steps], pv[:a.steps], dur[:a.steps], times[:a.steps]
    ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(cfg, ph)
    S, g, rec = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93 if RNG[ctrl] else 1.0, seed=0, variant="all")
    js = pv.max(axis=0) > 0
    corr = round(float(np.corrcoef(S[:, js].ravel(), lite.sensitivity(cfg, p, q, pv, ph)[:, js].ravel())[0, 1]), 4)
    kw_ctrl = dict(grp=g, feeder=g // 3, heads=heads, metered=np.arange(70), report=False, rng=RNG[ctrl], margin=0.0, S=S, rho=0.0,
                   headexact=True, guard="pred", sest=None, vwlocal=None)
    t0 = time.time()
    base, _ = lite.chunked(cfg, p, q, pv, ph, **kw_ctrl)
    sb = T2.summary(base, pv, dur, ph)
    used = base["pv_actual_W"][:, :70]
    hours = np.array([int(x[11:13]) for x in times.astype(str)])
    months = np.array([x[:7] for x in times.astype(str)])
    curt = np.clip(pv - used, 0, None)
    load = p[:, np.arange(70), ph]
    curt_ph = np.stack([curt[:, ph == k].sum(axis=1) for k in range(3)], axis=1)
    net_ph = np.stack([(load - used)[:, ph == k].sum(axis=1) for k in range(3)], axis=1)
    md0 = t3.monthly_md(base["grid_W"], months)
    load_kw, pv_kw = load.sum(axis=1) / 1e3, pv.sum(axis=1) / 1e3
    cfg_s = station_cfg(cfg)
    for pol in a.policies:
        t1 = time.time()
        if pol in ("none", "reserve"):
            s, md, soc, e_ch, e_dis = sb, md0, np.zeros(len(p)), 0.0, 0.0
        else:
            ch, dis, soc = t3.dispatch(pol, curt_ph, net_ph, hours, dur)
            n = len(p)
            p_ext = np.zeros((n, 3, 3)); pv_ext = np.zeros((n, 3))
            for k in range(3):
                p_ext[:, k, k] = ch[:, k]; pv_ext[:, k] = dis[:, k]
            res, _ = lite.chunked(cfg_s, T2.Aug(p, (p_ext, pv_ext)), q, pv, ph, **kw_ctrl)
            s = T2.summary(res, pv, dur, ph)
            md = t3.monthly_md(res["grid_W"], months)
            e_ch = float((ch.sum(axis=1) * dur).sum() / 1e6); e_dis = float((dis.sum(axis=1) * dur).sum() / 1e6)
        useful = s["pv_delivered_MWh"] - (e_ch - e_dis)
        gain = useful - sb["pv_delivered_MWh"]
        md_cut = float((md0 - md).sum())
        row = {"net": a.net, "package": a.pkg, "ctrl": ctrl, "kw": a.kw, "year": a.year, "policy": pol, "unit_kVA": t3.P_KW, "unit_kWh": t3.C_KWH,
               "learn_corr": corr,
               "map_accuracy": rec["map_accuracy"], **s,
               "charged_MWh": round(e_ch, 2), "discharged_MWh": round(e_dis, 2), "useful_MWh": round(useful, 2), "gain_MWh": round(gain, 2),
               "md_mean_kW": round(float(md.mean()), 1), "md_cut_kW_months": round(md_cut, 1),
               "value_energy_RM": [round(gain * 1000 * x) for x in t3.TARIFF], "value_peak_RM": [round(md_cut * x) for x in t3.MD],
               "island_2h_share": None if pol == "none" else round(t3.island_share(load_kw, pv_kw, t3.C_KWH * np.ones(len(p)) if pol == "reserve" else soc), 3),
               "runtime_s": round(time.time() - t1)}
        row["value_total_RM"] = [row["value_energy_RM"][i] + row["value_peak_RM"][i] for i in range(2)]
        print(json.dumps(row), flush=True)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
