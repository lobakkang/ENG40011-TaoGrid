"""Year-long closed loop of the final design with variations (review r17, 28 November 2026).

B2 Tier 1 (regulator +/-10 %), 2025, 16 kWp, the final controller (lite.control with --design V --K 70 --margins 0
--fix 1 --rho 0 --headexact 1 --guard pred), every home or a random half (--adopt 0.5 --seed N, drawn as lite.py).
Table and feeder-phase map:
  default      learn_s2.py (7 days, --learn_noise volts, default 0.5): the non-causal study probe
  --tables F --key 14   the CAUSAL tables learned in the twin's commissioning week (Demo/hd90_proto_week.py --save F)
Variations of FS07:
  --vnoise V   every voltage reading the controller uses in operation carries normal noise of V volts (class 0.5 meters:
               1.2 V), drawn afresh at each reading; the result is judged on the true voltages
  --delay 1    the set-points (export limits and regulator ratios) are applied one 15-minute interval late: the limits
               found for interval t act in t+1 as a cap on each inverter's output, the ratios of t are used in t+1
Reported: hours above 252 V, below 216 V, phase and transformer overload, PV delivered, and the voltage unbalance
factor (VUF, negative over positive sequence, the solver's VUF_percent) at every home node: highest, 99th percentile,
hours with any home above 1.3 % (the NEM limit), homes ever above 1.3 %.

Usage: python hd90_closed_loop.py [--adopt 0.5 --seed 1] [--tables x.npz --key 14] [--vnoise 1.2] [--delay 1] --out x.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite  # noqa: E402
import learn_s2  # noqa: E402
from lite import ts, ex, M, feeder_groups, RNG, Network  # noqa: E402

KEYS = ["house_voltage_RMS", "pv_actual_W", "phase_loading", "transformer_VA", "loss_W", "grid_W", "VUF_percent"]


def collect(rs):
    out = {x: np.concatenate([r[x] for r in rs]) for x in KEYS}
    out["status"] = {x: np.concatenate([r["status"][x] for r in rs]) for x in ("phase_capacity_ok", "transformer_ok")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kw", type=float, default=16.0)
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tables", default="")
    ap.add_argument("--key", default="14")
    ap.add_argument("--learn_noise", type=float, default=0.5)
    ap.add_argument("--vnoise", type=float, default=0.0)
    ap.add_argument("--delay", type=int, default=0, choices=[0, 1])
    ap.add_argument("--steps", type=int, default=0, help="first N steps only (smoke test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    ts.NETWORK = M / "Baselines" / "networks" / "B2.json"
    ex.STATE["tan"] = 0.0
    cfg = ts.load_network(a.kw); cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, a.kw)
    if a.steps:
        p, q, pv, dur = p[:a.steps], q[:a.steps], pv[:a.steps], dur[:a.steps]
    ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(cfg, ph)
    if a.adopt < 1:
        has = np.zeros(70, bool)
        has[np.random.default_rng(a.seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
        pv = pv * has[None, :]
    js = pv.max(axis=0) > 0
    S0 = lite.sensitivity(cfg, p, q, pv, ph)
    if a.tables:
        z = np.load(a.tables)
        S, g = z[f"S{a.key}"], z[f"g{a.key}"].astype(int)
        source = f"{Path(a.tables).name}:{a.key}d"
    else:
        S, g, _ = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, 7, a.learn_noise, kc=0.93, seed=a.seed, variant="all")
        source = f"learn_s2 7 d, {a.learn_noise} V"
    kw_ctrl = dict(grp=g, feeder=g // 3, heads=heads, metered=np.arange(70), report=False, rng=RNG["reg_l1t"], margin=0.0, S=S, rho=0.0,
                   headexact=True, guard="pred", sest=None, vwlocal=None)
    rng = np.random.default_rng(4000 + a.seed)
    hv = ts.house_v

    def noisy(r, ph_):
        v = hv(r, ph_)
        return v + rng.normal(0.0, a.vnoise, v.shape)

    rs, used_all, k_all = [], [], []
    for s in range(0, len(p), lite.CHUNK):
        sl = slice(s, s + lite.CHUNK)
        if a.vnoise > 0:
            ts.house_v = noisy
        try:
            r, used, k = lite.control(cfg, p[sl], q[sl], pv[sl], ph, **kw_ctrl)
        finally:
            ts.house_v = hv
        rs.append(r); used_all.append(used); k_all.append(k)
    used = np.concatenate(used_all); k = np.concatenate(k_all)
    if a.delay:
        cap = np.where(used < pv - 1.0, used, np.inf)                 # a home held back has a limit, the others none
        cap_l = np.vstack([np.full((1, 70), np.inf), cap[:-1]])
        k_l = np.vstack([k[:1], k[:-1]])
        used_l = np.minimum(pv, cap_l)
        rs = [ts.run(cfg, p[s:s + lite.CHUNK], q[s:s + lite.CHUNK], used_l[s:s + lite.CHUNK], k_l[s:s + lite.CHUNK])
              for s in range(0, len(p), lite.CHUNK)]
    r = collect(rs)
    m = ts.metrics(r, pv, None, dur, ph)
    c = Network(cfg)
    vuf = r["VUF_percent"][:, c.hnode[:70] - 1]
    row = {"net": "B2", "tier": 1, "kw": a.kw, "adopt": a.adopt, "seed": a.seed, "year": 2025, "table": source,
           "table_corr": round(float(np.corrcoef(S[:, js].ravel(), S0[:, js].ravel())[0, 1]), 4), "map_accuracy": round(float((g == grp).mean()), 3),
           "vnoise_V": a.vnoise, "delay_intervals": a.delay,
           **{x: m[x] for x in ("vmax_V", "vmin_V", "ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h",
                                 "max_phase_loading", "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct")},
           "vuf_max_pct": round(float(vuf.max()), 3), "vuf_p99_pct": round(float(np.percentile(vuf, 99)), 3),
           "vuf_over_1p3_h": float(((vuf > 1.3).any(axis=1) * dur).sum()), "vuf_homes_ever_over_1p3": int((vuf > 1.3).any(axis=0).sum()),
           "runtime_s": round(time.time() - t0)}
    row["ok"] = row["ov_community_h"] == 0 and row["uv_community_h"] == 0 and row["phase_overload_h"] == 0 and row["transformer_overload_h"] == 0
    Path(a.out).write_text(json.dumps(row, indent=1), encoding="utf-8")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
