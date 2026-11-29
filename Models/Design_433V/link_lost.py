"""Station link lost: the final fallback over whole years (T60 follow-up, 15 November 2026, second version).

When a home device misses its updates for 3 minutes, its inverter stops (zero output). This needs no metering at the
home and is the same rule whether one device or the whole link has failed. With every inverter stopped the feeder
carries load only, so the result does not depend on the PV size or on which homes have PV, and one year covers an
outage of any start and any length. The series regulator then sets each phase from its own current (line-drop
control), with the specified regulator: +/-10 % in 2.5 % steps, and its phases at most `spread` apart.

  ldc      line-drop control at compensation z (ohm), target the middle of 216-252 V, as no_comms_study.ldc_vw but
           with the regulator's real steps
  none     no regulator (step 1.0), the reference

Usage: python link_lost.py B1 --year 2025 --z 0.12 --spread 0.025 [--rule none] [--out file.jsonl]
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import link_fallback as lf  # noqa: E402

ts, ex, nc = lf.ts, lf.ex, lf.nc
STEP, RANGE = 0.025, 0.10


def ldc(cfg, p, q, z, spread, kmax=None):
    """Line-drop control on a feeder with no PV output: each phase's step from its own current."""
    T = len(p)
    c = nc.Network(cfg)
    steps = np.arange(-RANGE, RANGE + 1e-9, STEP)
    root = np.flatnonzero(c.parent == 0)
    pv0 = np.zeros((T, 70))
    k = np.ones((T, 3))
    for _ in range(3):
        r = ts.run(cfg, p, q, pv0, k)
        i = r["edge_current"][:, root, :3].sum(axis=1)
        v_reg = c.source[:3][None, :] * k
        v_end = np.abs(v_reg - z * i)
        want = (ts.VMIN + ts.VMAX) / 2 / (v_end / k)
        k = 1 + steps[np.abs(want[:, :, None] - (1 + steps)[None, None, :]).argmin(axis=2)]
        if kmax is not None:
            k = np.minimum(k, kmax)
        if spread is not None:
            k = np.minimum(k, k.min(axis=1, keepdims=True) + spread + 1e-9)
    return ts.run(cfg, p, q, pv0, k), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--z", type=float, default=0.12)
    ap.add_argument("--spread", type=float)
    ap.add_argument("--rule", default="ldc", choices=("ldc", "none"))
    ap.add_argument("--kmax", type=float, help="highest regulator step allowed (ratio)")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    ts.NETWORK = lf.M / "Baselines" / "networks" / f"{a.net}.json"
    ex.STATE["tan"] = 0.0
    cfg = ts.load_network(16)
    cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, tiso = ts.year_inputs(cfg, a.year, 16)
    dur = np.asarray(dur, float)
    if a.rule == "ldc":
        r, k = ldc(cfg, p, q, a.z, a.spread, a.kmax)
    else:
        k = np.ones((len(p), 3))
        r = ts.run(cfg, p, q, np.zeros((len(p), 70)), k)
    v = ts.house_v(r, ph)
    hi = (v > ts.VMAX + 1e-8).any(axis=1)
    lo = (v < ts.VMIN - 1e-8).any(axis=1)
    over = ~(r["status"]["phase_capacity_ok"] & r["status"]["transformer_ok"])
    bad = np.flatnonzero(hi | lo)
    clock = collections.Counter(str(tiso[i])[11:16] for i in bad)
    row = {"net": a.net, "year": a.year, "rule": a.rule, "z": a.z, "spread": a.spread, "kmax": a.kmax, "step": STEP, "range": RANGE,
           "ov_h": float((hi * dur).sum()), "uv_h": float((lo * dur).sum()), "overload_h": float((over * dur).sum()),
           "steps_out": int(len(bad)), "vmax_V": round(float(v.max()), 2), "vmin_V": round(float(v.min()), 2),
           "k_min": float(k.min()), "k_max": float(k.max()), "clock": dict(clock.most_common()),
           "bad_times": [str(tiso[i]) for i in bad], "pv_lost_MWh": round(float((pv * dur[:, None]).sum() / 1e6), 1),
           "runtime_s": round(time.time() - t0, 1)}
    print(json.dumps({x: row[x] for x in row if x != "bad_times"}), flush=True)
    if a.out:
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
