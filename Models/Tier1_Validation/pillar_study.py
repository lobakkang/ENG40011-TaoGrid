"""Utility-owned pillar storage on the LV feeders, solved in the network with the revised L1t control.

One three-phase storage unit per feeder is connected at a feeder pillar (main-cable tap node). The unit is
modelled as three single-phase terminals behind a very short link, so each phase can charge or discharge
independently (four-leg converter). Charging is a constant-power load, discharging a constant-power injection.

Dispatch (L2, screening level, sequential state of charge over the year):
  1. Run the revised L1t (taogrid_l1t2) without storage and record each home's curtailed PV.
  2. Charge, per feeder and phase, at the curtailed PV power of that feeder phase, limited by the unit's
     per-phase power (P/3) and remaining capacity. Charging therefore only absorbs power that L1t would
     otherwise have curtailed.
  3. Discharge only when the unit is not charging, between 17:00 and 08:00, at most the feeder phase's net
     import (load minus PV), so discharge never creates new export or new peaks.
  4. Re-run the revised L1t with the storage terminals as fixed injections. L1t restores home output where
     the storage has made room and still enforces every voltage and thermal limit.

Useful PV energy = PV delivered by the homes - (energy charged - energy discharged), i.e. storage losses and
energy left in store at year end are subtracted. Round-trip efficiency 90 %.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402

ETA = np.sqrt(0.90)  # one-way efficiency
FEEDER_FIRST_NODE = {1: 1, 2: 25, 3: 48}  # tap k of feeder f is node FEEDER_FIRST_NODE[f] + k


def build_cfg(kw, taps):
    """Network with one storage unit per feeder at main-cable tap index taps[f-1]."""
    cfg = ts.load_network(kw)
    template = cfg["edges"][1]
    sites = []
    for f, tap in zip((1, 2, 3), taps):
        node = FEEDER_FIRST_NODE[f] + tap
        sites.append((f, node))
        for a in range(3):
            new = len(cfg["edges"]) + 1
            cfg["edges"].append({
                "parent": node, "child": new, "kind": "pillar_link", "feeder": f, "label": f"F{f} pillar {'ABC'[a]}",
                "R_ohm": (np.asarray(template["R_ohm"]) * 0.01).tolist(),
                "X_ohm": (np.asarray(template["X_ohm"]) * 0.01).tolist(),
            })
            cfg["houses"].append({
                "id": f"S{f}{'ABC'[a]}", "node": new, "feeder": f, "phase": "ABC"[a], "supply": "single_phase",
                "pv": {"model": "storage", "phases": "single_phase", "phase": "ABC"[a],
                       "AC_W": 1e6, "DC_W": 1e6, "max_phase_A": 1e4},
            })
    return cfg, sites


RNG = 0.10  # regulator range, 0 = Tier 1a (no regulator), set by --rng


def run_l1t(cfg, p, q, pv, ph, tx_cap, extra=None):
    keep = {"v": [], "used": [], "loading": [], "grid": [], "phase_ok": [], "tx_ok": []}
    for s in range(0, len(p), ts.CHUNK):
        sl = slice(s, s + ts.CHUNK)
        ex = None if extra is None else (extra[0][sl], extra[1][sl])
        r, used, _ = ts.l1t_joint(cfg, p[sl], q[sl], pv[sl], ph, rng=RNG, tx_cap=tx_cap, extra=ex)
        keep["v"].append(ts.house_v(r, ph)); keep["used"].append(r["pv_actual_W"][:, :70])
        keep["loading"].append(r["phase_loading"].max(axis=2)); keep["grid"].append(r["grid_W"])
        keep["phase_ok"].append(r["status"]["phase_capacity_ok"]); keep["tx_ok"].append(r["status"]["transformer_ok"])
    return {k2: np.concatenate(v2) for k2, v2 in keep.items()}


def summarise(res, dur):
    v = res["v"]
    return {
        "ov_h": float(((v > ts.VMAX + 1e-8).any(axis=1) * dur).sum()),
        "uv_h": float(((v < ts.VMIN - 1e-8).any(axis=1) * dur).sum()),
        "line_overload_h": float((~res["phase_ok"] * dur).sum()),
        "tx_overload_h": float((~res["tx_ok"] * dur).sum()),
        "max_line_loading": round(float(res["loading"][:, 1:71].max()), 3),
        "max_tx_loading": round(float(res["loading"][:, 0].max()), 3),
        "pv_home_MWh": round(float((res["used"].sum(axis=1) * dur).sum() / 1e6), 1),
        "export_to_MV_MWh": round(float((-res["grid"].clip(max=0) * dur).sum() / 1e6), 1),
        "import_from_MV_MWh": round(float((res["grid"].clip(min=0) * dur).sum() / 1e6), 1),
    }


def dispatch(curt_fa, net_load_fa, hours, dur, P_kW, C_kWh):
    """Sequential SOC per unit. curt_fa, net_load_fa: (T, 3 units, 3 phases) in W."""
    T = len(dur)
    pph = P_kW * 1000 / 3
    ch = np.minimum(curt_fa, pph)
    dis = np.zeros_like(ch)
    window = (hours >= 17) | (hours < 8)
    soc = np.zeros(3)
    cap = C_kWh
    for t in range(T):
        c = ch[t]
        e_in = c.sum(axis=1) * dur[t] / 1000 * ETA  # kWh per unit
        room = np.maximum(cap - soc, 0.0)
        scale = np.where(e_in > room, np.where(e_in > 0, room / np.maximum(e_in, 1e-12), 0), 1.0)
        c *= scale[:, None]
        soc += c.sum(axis=1) * dur[t] / 1000 * ETA
        if window[t]:
            d = np.where(c.sum(axis=1, keepdims=True) > 0, 0.0, np.minimum(net_load_fa[t].clip(min=0), pph))
            e_out = d.sum(axis=1) * dur[t] / 1000 / ETA
            sc = np.where(e_out > soc, np.where(e_out > 0, soc / np.maximum(e_out, 1e-12), 0), 1.0)
            d *= sc[:, None]
            soc = np.maximum(soc - d.sum(axis=1) * dur[t] / 1000 / ETA, 0.0)
            dis[t] = d
    return np.clip(ch, 0, None), np.clip(dis, 0, None)


def home_storage(pv, used, p, dur, times):
    """Household PV-only storage screening, same rules as storage_sizing.py (daily, RTE 90 %)."""
    out = {}
    curt_w = np.clip(pv - used, 0, None)
    load_w = p.sum(axis=2)
    ts_ = times.astype(str)
    day = np.array([t[:10] for t in ts_]); hour = np.array([int(t[11:13]) for t in ts_])
    night = (hour >= 18) | (hour < 6)
    days, idx = np.unique(day, return_inverse=True)
    nl = np.zeros((len(days), 70)); np.add.at(nl, idx, load_w * night[:, None] * dur[:, None] / 1000)
    for P_kw, C in ((3.0, 10.0), (5.0, 15.0), (5.0, 20.0)):
        cd = np.zeros((len(days), 70))
        np.add.at(cd, idx, np.minimum(curt_w, P_kw * 1000) * dur[:, None] / 1000)
        stored = np.minimum(cd, C) * 0.90
        home = np.minimum(stored, nl)
        key = f"P{int(P_kw)}_C{int(C)}"
        out[f"home_recovered_MWh_{key}"] = round(float(stored.sum() / 1000), 1)
        out[f"home_night_export_MWh_{key}"] = round(float((stored - home).sum() / 1000), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--kw", type=float, nargs="+", default=[10.0])
    ap.add_argument("--taps", type=int, nargs="+", default=[9], help="same tap index on every feeder")
    ap.add_argument("--units", nargs="*", default=["30:75", "70:233", "100:350", "120:467"], help="P_kW:C_kWh per feeder")
    ap.add_argument("--tx_cap", type=float, default=0.98)
    ap.add_argument("--steps", type=int, default=0, help="limit to the first N 15-min steps (quick scan)")
    ap.add_argument("--out", default="results/pillar_storage.jsonl")
    ap.add_argument("--network", default="", help="network json (default: the C09 benchmark, B1)")
    ap.add_argument("--rng", type=float, default=0.10, help="regulator range, 0 for Tier 1a + storage")
    a = ap.parse_args()
    global RNG
    RNG = a.rng
    if a.network:
        ts.NETWORK = Path(a.network).resolve()
    for kw in a.kw:
        cfg0 = ts.load_network(kw)
        p, q, pv, dur, ph, times = ts.year_inputs(cfg0, a.year, kw)
        if a.steps:
            p, q, pv, dur, times = p[:a.steps], q[:a.steps], pv[:a.steps], dur[:a.steps], times[:a.steps]
        hours = np.array([int(t[11:13]) for t in times.astype(str)])
        feeder = np.array([h["feeder"] for h in cfg0["houses"]])
        # resume support: skip what the output file already holds (runs can be cut by a reboot)
        outp = HERE / a.out
        done = set()
        if outp.exists():
            for line in outp.read_text(encoding="utf-8").splitlines():
                try:
                    m0 = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if m0.get("year") == a.year and m0.get("tx_cap") == a.tx_cap and m0.get("steps") == len(p):
                    done.add((m0["kw"], m0["case"], m0.get("tap"), m0.get("P_kW_per_unit"), m0.get("C_kWh_per_unit")))
        todo = [(tap, *(float(x) for x in u.split(":"))) for tap in a.taps for u in a.units]
        todo = [x for x in todo if (kw, "pillar", x[0], x[1], x[2]) not in done]
        base_done = (kw, "no storage", None, None, None) in done
        if base_done and not todo:
            print(f"skip {a.year} {kw} kWp: already complete", flush=True)
            continue
        t0 = time.time()
        base = run_l1t(cfg0, p, q, pv, ph, a.tx_cap)
        sb = summarise(base, dur)
        curt = np.clip(pv - base["used"], 0, None)
        load = p[:, np.arange(70), ph]
        curt_fa = np.zeros((len(p), 3, 3)); net_fa = np.zeros((len(p), 3, 3))
        for f in (1, 2, 3):
            for ph_i in range(3):
                m = (feeder == f) & (ph == ph_i)
                curt_fa[:, f - 1, ph_i] = curt[:, m].sum(axis=1)
                net_fa[:, f - 1, ph_i] = load[:, m].sum(axis=1) - base["used"][:, m].sum(axis=1)
        row = {"year": a.year, "kw": kw, "tx_cap": a.tx_cap, "steps": len(p), "case": "no storage",
               "pv_available_MWh": round(float((pv.sum(axis=1) * dur).sum() / 1e6), 1), **sb,
               "useful_MWh": sb["pv_home_MWh"], **home_storage(pv, base["used"], p, dur, times),
               "runtime_s": round(time.time() - t0)}
        if not base_done:
            print(json.dumps(row), flush=True)
            with open(HERE / a.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        for tap in a.taps:
            cfg, sites = build_cfg(kw, [tap, tap, tap])
            for _, P_kW, C_kWh in [x for x in todo if x[0] == tap]:
                t0 = time.time()
                ch, dis = dispatch(curt_fa, net_fa, hours, dur, P_kW, C_kWh)
                n = len(p)
                p_ext = np.zeros((n, 9, 3)); pv_ext = np.zeros((n, 9))
                for i in range(3):
                    for ph_i in range(3):
                        p_ext[:, 3 * i + ph_i, ph_i] = ch[:, i, ph_i]
                        pv_ext[:, 3 * i + ph_i] = dis[:, i, ph_i]
                res = run_l1t(cfg, p, q, pv, ph, a.tx_cap, extra=(p_ext, pv_ext))
                s = summarise(res, dur)
                e_ch = float((ch.sum(axis=(1, 2)) * dur).sum() / 1e6)
                e_dis = float((dis.sum(axis=(1, 2)) * dur).sum() / 1e6)
                row = {"year": a.year, "kw": kw, "tx_cap": a.tx_cap, "steps": n, "case": "pillar",
                       "tap": tap, "sites": [x[1] for x in sites], "P_kW_per_unit": P_kW, "C_kWh_per_unit": C_kWh,
                       **s, "charged_MWh": round(e_ch, 1), "discharged_MWh": round(e_dis, 1),
                       "useful_MWh": round(s["pv_home_MWh"] - (e_ch - e_dis), 1),
                       "gain_vs_no_storage_MWh": round(s["pv_home_MWh"] - (e_ch - e_dis) - sb["pv_home_MWh"], 1),
                       "runtime_s": round(time.time() - t0)}
                print(json.dumps(row), flush=True)
                with open(HERE / a.out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
