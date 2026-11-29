"""Tier 2 pillar storage on top of the FINAL controller (report request, 28 November 2026).

The report's Tier 2 gains came from the acceptance matrix (accept433.py), which runs the earlier controller
(tier1_study.l1t_joint, every home metered, network model). Here the base is the final network-adaptive design exactly
as in matrix_sweep.py (lite.py --design V --K 70 --margins 0 --fix 1 --rho 0 --headexact 1 --guard pred --learn 7
--noise 0.5 --learnv 2: learned table and learned map), and Tier 2 is added on top with the dispatch of
Tier1_Validation/pillar_study.py unchanged:
  1. run the final controller without storage and record each home's curtailed PV
  2. one three-phase cabinet per feeder at main-cable tap 9 (nodes 10, 34, 57), P kW / C kWh each, four-leg
     converter (each phase on its own). Charge, per feeder and phase, at the curtailed PV of that feeder phase, limited by
     P/3 and the remaining capacity. Discharge only when not charging, 17:00-08:00, at most the feeder phase's net
     import (load minus PV), round trip 90 %, state of charge sequential over the year
  3. re-run the final controller with the cabinet terminals as fixed loads and injections. The controller restores
     home output where the storage has made room and still enforces every limit
Useful PV = PV delivered by the homes - (energy charged - energy discharged).
The dispatch reads the curtailment per physical feeder phase (the learned map is 100 % right with every home on PV and
95.7-100 % with half the homes, T65).

Usage: python hd90_tier2.py --net B2 --pkg A [--adopt 0.5 --seed 1] [--P 108 --C 215] --out results/hd90/x.jsonl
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
import hp  # noqa: E402,F401
import lite  # noqa: E402
from lite import ts, ex, M, feeder_groups, RNG  # noqa: E402
import learn_s2  # noqa: E402
sys.path.insert(0, str(M / "Tier1_Validation"))
import pillar_study as ps  # noqa: E402

PKG = {("B1", "B"): ("reg_l1t", 1.0), ("B2", "B"): ("reg_l1t", 1.0), ("B2", "A"): ("l1t", 0.9)}
SITES = {1: 10, 2: 34, 3: 57}              # main-cable tap 9 of each feeder (pillar_study FEEDER_FIRST_NODE + 9)


class Aug(np.ndarray):
    """Load array that carries the storage terminals along when lite.control indexes it by time step."""
    def __new__(cls, a, ext):
        o = np.asarray(a).view(cls)
        o.ext = ext
        return o

    def __array_finalize__(self, obj):
        self.ext = getattr(obj, "ext", None)

    def __getitem__(self, idx):
        base = np.asarray(self)[idx]
        if self.ext is not None and isinstance(idx, (slice, np.ndarray, list)) and np.ndim(base) == 3:
            return Aug(base, tuple(e[idx] for e in self.ext))
        return base


_run = ts.run


def run_ext(cfg, p, q, pv, k=None):
    ext = getattr(p, "ext", None)
    if ext is None:
        return _run(cfg, np.asarray(p), np.asarray(q), pv, k)
    pe, ve = ext
    P = np.concatenate([np.asarray(p), pe], axis=1)
    Q = np.concatenate([np.asarray(q), np.zeros_like(pe)], axis=1)
    r = _run(cfg, P, Q, np.concatenate([pv, ve], axis=1), k)
    r["pv_actual_W"] = r["pv_actual_W"][:, :70]
    return r


ts.run = run_ext


def storage_cfg(cfg):
    cfg = copy.deepcopy(cfg)
    tpl = cfg["edges"][1]
    for f, node in SITES.items():
        for a in range(3):
            new = len(cfg["edges"]) + 1
            cfg["edges"].append({"parent": node, "child": new, "kind": "pillar_link", "feeder": f, "label": f"F{f} pillar {'ABC'[a]}",
                                 "R_ohm": (np.asarray(tpl["R_ohm"]) * 0.01).tolist(), "X_ohm": (np.asarray(tpl["X_ohm"]) * 0.01).tolist(),
                                 "phase_rating_A": 1e4, "neutral_qualification_A": 1e4, "length_m": 1.0})
            cfg["houses"].append({"id": f"S{f}{'ABC'[a]}", "node": new, "feeder": f, "phase": "ABC"[a], "supply": "single_phase",
                                  "pv": {"model": "storage", "phases": "single_phase", "phase": "ABC"[a], "AC_W": 1e6, "DC_W": 1e6, "max_phase_A": 1e4}})
    return cfg


def summary(r, pv, dur, ph):
    m = ts.metrics(r, pv, None, dur, ph)
    return {x: m[x] for x in ("ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "vmax_V", "vmin_V",
                               "max_phase_loading", "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--pkg", required=True, choices=["A", "B"])
    ap.add_argument("--kw", type=float, default=16.0)
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--P", type=float, default=108.0)
    ap.add_argument("--C", type=float, default=215.0)
    ap.add_argument("--steps", type=int, default=0, help="first N steps only (smoke test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ctrl, pf = PKG[(a.net, a.pkg)]
    t0 = time.time()
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}.json"
    ex.STATE["tan"] = float(np.tan(np.arccos(pf))) if pf < 1 else 0.0
    cfg = ts.load_network(a.kw); cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, times = ts.year_inputs(cfg, 2025, a.kw)
    if a.steps:
        p, q, pv, dur, times = p[:a.steps], q[:a.steps], pv[:a.steps], dur[:a.steps], times[:a.steps]
    ex.STATE["ph"] = ph
    feeder_true, heads, grp = feeder_groups(cfg, ph)
    if a.adopt < 1:
        has = np.zeros(70, bool)
        has[np.random.default_rng(a.seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
        pv = pv * has[None, :]
    S, g, rec = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93 if RNG[ctrl] else 1.0, seed=a.seed, variant="all")
    kw_ctrl = dict(grp=g, feeder=g // 3, heads=heads, metered=np.arange(70), report=False, rng=RNG[ctrl], margin=0.0, S=S, rho=0.0,
                   headexact=True, guard="pred", sest=None, vwlocal=None)
    r0, _ = lite.chunked(cfg, p, q, pv, ph, **kw_ctrl)
    s0 = summary(r0, pv, dur, ph)
    used0 = r0["pv_actual_W"][:, :70]
    curt = np.clip(pv - used0, 0, None)
    load = p[:, np.arange(70), ph]
    fdr = np.array([h["feeder"] for h in cfg["houses"][:70]])
    T = len(p)
    curt_fa = np.zeros((T, 3, 3)); net_fa = np.zeros((T, 3, 3))
    for f in (1, 2, 3):
        for k in range(3):
            m = (fdr == f) & (ph == k)
            curt_fa[:, f - 1, k] = curt[:, m].sum(axis=1)
            net_fa[:, f - 1, k] = (load - used0)[:, m].sum(axis=1)
    hours = np.array([int(t[11:13]) for t in times.astype(str)])
    ch, dis = ps.dispatch(curt_fa, net_fa, hours, dur, a.P, a.C)
    p_ext = np.zeros((T, 9, 3)); pv_ext = np.zeros((T, 9))
    for i in range(3):
        for k in range(3):
            p_ext[:, 3 * i + k, k] = ch[:, i, k]
            pv_ext[:, 3 * i + k] = dis[:, i, k]
    e_ch = float((ch.sum(axis=(1, 2)) * dur).sum() / 1e6)
    e_dis = float((dis.sum(axis=(1, 2)) * dur).sum() / 1e6)
    cfg_s = storage_cfg(cfg)
    r1, _ = lite.chunked(cfg_s, Aug(p, (p_ext, pv_ext)), q, pv, ph, **kw_ctrl)
    s1 = summary(r1, pv, dur, ph)
    row = {"net": a.net, "package": a.pkg, "ctrl": ctrl, "pf": pf, "kw": a.kw, "adopt": a.adopt, "seed": a.seed, "year": 2025,
           "P_kW_per_unit": a.P, "C_kWh_per_unit": a.C, "units": 3, "sites": list(SITES.values()),
           "learn_map_accuracy": rec["map_accuracy"],
           "without_tier2": s0, "with_tier2": s1,
           "charged_MWh": round(e_ch, 2), "discharged_MWh": round(e_dis, 2), "net_storage_charge_MWh": round(e_ch - e_dis, 2),
           "useful_without_MWh": s0["pv_delivered_MWh"],
           "useful_with_MWh": round(s1["pv_delivered_MWh"] - (e_ch - e_dis), 3),
           "gain_useful_MWh": round(s1["pv_delivered_MWh"] - (e_ch - e_dis) - s0["pv_delivered_MWh"], 3),
           "runtime_s": round(time.time() - t0)}
    print(json.dumps(row), flush=True)
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
