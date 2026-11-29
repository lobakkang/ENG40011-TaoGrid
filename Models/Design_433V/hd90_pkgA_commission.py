"""Ways for Package A to commission itself at 433 V (report request, 28 November 2026). T66 showed that causal probing on
B2 Package A cannot start: with no PV the network already reaches 251.5 V. Two candidates, 2025, 16 kWp, every home (--adopt 0.5 --seed N: half the homes, draw N as lite.py):

  --mode tap      the transformer tap one step (2.5 %) lower for the commissioning days only (source 433 / 1.025 V),
                  causal probing as hd90_causal_probing_vw.py (1-minute decisions on held 15-minute load and PV, local
                  Volt-Watt 251.5-254.5 V, margin m, load look-back hist), then the tap back at nominal for operation.
                  NOTE: this needs two manual tap changes at the substation (with outages), against the project's rule
                  of no manual tap changing; it is tested here as an option only.
  --mode passive  no probing. Before a table exists the controller runs as the final design without the table (lite.py
                  --design V --fix 0: every home measured, export limits and Volt-Watt from the seen voltages, local
                  Volt-Watt 251.5-254.5 V), and the table and map are learned from its own normal operation (the
                  changes of its curtailment and of the sun) over the first N days, with the reading errors of
                  learn_s2.py (noise V on the voltages, 1 % on the outputs), learn_s2.learn_map and learn_s2.fit (GLS,
                  structure) unchanged. Limitation: in these first days the controller's thermal check uses each
                  home's feeder (feeder-head current) from the network model, as no map is learned yet; with every
                  home measured the map is not used for anything else (no silent homes).
  --mode q        no field work: causal probing as --mode tap at the nominal tap, with the inverters absorbing reactive
                  power at power factor --pf_probe while probing (Q = P x tan(acos pf), on the exporting power, as
                  explore.py; Package A runs at 0.90 anyway, the NEM form allows 0.85 lagging). The rule already probes only
                  where the predicted headroom allows (share 0 otherwise); --days 7 14 28 for longer commissioning.
                  Operation afterwards at the package's own power factor (0.90).
For each learned table (days given by --days), the closed loop over 2025 at the nominal tap with that table and map:
lite.chunked with the final settings (--design V --K 70 --margins 0 --fix 1 --rho 0 --headexact 1 --guard pred), as
matrix_sweep.py. Reported: minutes outside 216-252 V during the commissioning days (daylight and night), the highest and
lowest voltage, correlation of the learned with the true table, map accuracy, PV delivered in the commissioning days,
and the closed-loop hours above 252 V, below 216 V, overload and MWh.

Usage: python hd90_pkgA_commission.py --case B2A --mode tap --noise 0.5 --days 3 7 14 --out x.json
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

import learn_s2 as L2
import lite
from lite import ts, ex, M, feeder_groups, Network, RNG
from commission_week import CASES
import hd90_causal_probing_vw as V

HERE = Path(__file__).resolve().parent


def closed_loop(cfg, p, q, pv, ph, heads, ctrl, S, g, dur):
    r, _ = lite.chunked(cfg, p, q, pv, ph, grp=g, feeder=g // 3, heads=heads, metered=np.arange(70), report=False, rng=RNG[ctrl],
                        margin=0.0, S=S, rho=0.0, headexact=True, guard="pred", sest=None, vwlocal=None)
    m = ts.metrics(r, pv, None, dur, ph)
    return {x: m[x] for x in ("ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "vmax_V", "vmin_V",
                               "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct")}


def passive_data(cfg, p, q, pv, ph, heads, days, ctrl, grp_model):
    """The final controller without a table over the first `days` days, with the local Volt-Watt."""
    n = 96 * days
    r, used, k = lite.control(cfg, p[:n], q[:n], pv[:n], ph, grp=grp_model, feeder=grp_model // 3, heads=heads, metered=np.arange(70),
                              report=False, rng=RNG[ctrl], margin=0.0, S=None, rho=None, headexact=False, guard="band",
                              vwlocal=(V.VW1, V.VW2))
    v = ts.house_v(r, ph)
    day = pv[:n].max(axis=1) > 0
    c = Network(cfg)
    bus = r["node_voltage"][:, c.child[0], :]
    vb = bus[:, :3] - bus[:, 3:4]
    station = np.stack([np.real(vb * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1).reshape(n, 9)
    d = dict(v=np.where(day[:, None], v, np.nan), out=r["pv_actual_W"][:, :70], station=station, bus=np.abs(vb),
             pair=day[:-1] & day[1:], off=np.zeros((n, 70), bool))
    ov, uv = (v > ts.VMAX + 1e-6).any(axis=1), (v < ts.VMIN - 1e-6).any(axis=1)
    m = {"daylight_min_above_252": float((ov & day).sum() * 15), "daylight_min_below_216": float((uv & day).sum() * 15),
         "night_min_above_252": float((ov & ~day).sum() * 15), "night_min_below_216": float((uv & ~day).sum() * 15),
         "vmax_V": round(float(v.max()), 2), "vmin_V": round(float(v.min()), 2),
         "pv_delivered_MWh": round(float((r["pv_actual_W"][:, :70] * 0.25).sum() / 1e6), 3),
         "pv_available_MWh": round(float((pv[:n] * 0.25).sum() / 1e6), 3)}
    return d, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--mode", required=True, choices=["tap", "passive", "q"])
    ap.add_argument("--pf_probe", type=float, default=0.9, help="mode q: inverter power factor while probing (absorbing)")
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--hist", type=int, default=1)
    ap.add_argument("--days", nargs="+", type=int, default=[3, 7, 14])
    ap.add_argument("--loop_days", nargs="+", type=int, default=None, help="tables to close the loop with (default: all)")
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    net, ctrl, pf = CASES[a.case]
    ts.NETWORK = M / "Baselines" / "networks" / f"{net}.json"
    ex.STATE["tan"] = float(np.tan(np.arccos(pf))) if pf < 1 else 0.0
    cfg = ts.load_network(16.0); cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, 16.0)
    ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(cfg, ph)
    if a.adopt < 1:                                           # PV on a random share of the homes, drawn as in lite.py
        has = np.zeros(70, bool)
        has[np.random.default_rng(a.seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
        pv = pv * has[None, :]
    kc = 0.93 if RNG[ctrl] else 1.0
    S0 = lite.sensitivity(cfg, p, q, pv, ph)
    js = pv.max(axis=0) > 0
    row = {"case": a.case, "mode": a.mode, "noise_V": a.noise, "kw": 16.0, "year": 2025, "adopt": a.adopt, "seed": a.seed}
    tables = {}
    if a.mode in ("tap", "q"):
        cfg_t = copy.deepcopy(cfg)
        if a.mode == "tap":
            cfg_t["source_line_V"] = ex.V433 / 1.025
        else:
            ex.STATE["tan"] = float(np.tan(np.arccos(a.pf_probe)))          # absorption while probing
            row["pf_probe"] = a.pf_probe
        if a.mode == "tap":
            row["tap_commissioning_V"] = round(ex.V433 / 1.025, 1)
        row.update({"margin_V": a.margin, "hist": a.hist, "lag_min": 1, "vw": 1})
        d, m = V.run_pass(cfg_t, p, q, pv, ph, heads, max(a.days), kc, 0, a.margin, a.noise, a.hist, 1, True, a.noise)
        row["commissioning"] = {"days": max(a.days),
                                **{k: round(float(m[x]), 3) for k, x in (("daylight_min_above_252", "ov_day"), ("daylight_min_below_216", "uv_day"),
                                                                        ("night_min_above_252", "ov_night"), ("night_min_below_216", "uv_night"),
                                                                        ("vmax_V", "vmax"), ("vmin_V", "vmin"), ("pv_delivered_MWh", "pv"),
                                                                        ("vw_removed_MWh", "vw_cut"), ("mean_share_daylight", "mean_share_daylight"),
                                                                        ("pv_available_MWh", "pv_available"))}}
        for days in a.days:
            tables[days] = V.fit_days(d, days, a.noise, 0) if d["out"][:96 * days].max() > 0 else None
        ex.STATE["tan"] = float(np.tan(np.arccos(pf))) if pf < 1 else 0.0              # operation at the package's power factor
    else:
        d, m = passive_data(cfg, p, q, pv, ph, heads, max(a.days), ctrl, grp)
        row["commissioning"] = {"days": max(a.days), **m}
        for days in a.days:
            tables[days] = V.fit_days(d, days, a.noise, 0)
    row["learned"] = {}
    for days, tb in tables.items():
        if tb is None:                                        # no inverter ever exported: nothing to learn from
            row["learned"][str(days)] = {"corr": None, "map_accuracy": None, "note": "no probing output in these days, no table"}
            continue
        S, g = tb
        e = {"corr": round(float(np.corrcoef(S[:, js].ravel(), S0[:, js].ravel())[0, 1]), 4),
             "map_accuracy": round(float((g == grp).mean()), 3)}
        if a.loop_days is None or days in a.loop_days:
            e["closed_loop_2025_nominal"] = closed_loop(cfg, p, q, pv, ph, heads, ctrl, S, g, dur)
        row["learned"][str(days)] = e
        print(days, json.dumps(e), flush=True)
    row["runtime_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(row, indent=1), encoding="utf-8")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
