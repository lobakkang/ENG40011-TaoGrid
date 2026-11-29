"""Training and test data for the voltage estimator and the meter check from the FINAL design (28 November 2026).

gen_data.py simulated the earlier controllers ('taogrid' regulator only, or taogrid_l1t2 without a regulator on B2).
This script simulates the final design instead: network B2 at 433 V, Tier 1 (series regulator, ratio range +/-10 %),
the network-adaptive controller with the table and feeder-phase map learned by learn_s2.py from that year's first
7 days (lite.py --design V --K 70 --margins 0 --fix 1 --rho 0 --headexact 1 --guard pred --learn 7 --noise 0.5
--learnv 2), PV on every home. Saved per 15-min step, in gen_data.py's format and units (float32):
  vh (T, 70) home voltage, k (T, 3) regulator ratio, vbus (T, 3) station bus voltage, P, Q (T, 3, 3) feeder-head
  power per feeder and phase, phase, feeder, tap, dur
and the regulator's unsettled states (gen_data.py --aux): ratio 1 and the settled ratio plus a random step of up to
+/-4 %, here at the PV output the final controller set (gen_data.py used the uncurtailed PV).
Output: data_B2final/vest_<year>_<kw>.npz and vest_<year>_<kw>_aux.npz

Usage: python gen_data_final.py --years 2021 2022 2023 2024 2025 --kw 8 12 16
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D433 = HERE.parents[1] / "Design_433V"
sys.path.insert(0, str(D433))
import lite  # noqa: E402
import learn_s2  # noqa: E402
from lite import ts, ex, M, feeder_groups, RNG, Network  # noqa: E402

OUT = HERE / "data_B2final"
OUT.mkdir(exist_ok=True)
HEADS = (1, 25, 48)
CTRL = "reg_l1t"


def collect(r, ph, k):
    v = r["node_voltage"]; i = r["edge_current"]
    vb = v[:, 1, :3] - v[:, 1, 3:4]
    S = np.stack([vb * np.conj(i[:, e, :3]) for e in HEADS], axis=1)
    return {"vh": ts.house_v(r, ph), "k": k, "vbus": np.abs(vb), "P": S.real, "Q": S.imag}


def one(year, kw):
    f = OUT / f"vest_{year}_{kw:g}.npz"
    fa = OUT / f"vest_{year}_{kw:g}_aux.npz"
    if f.exists() and fa.exists():
        print("exists", f.name, flush=True); return
    ts.NETWORK = M / "Baselines" / "networks" / "B2.json"
    ex.STATE["tan"] = 0.0
    cfg = ts.load_network(kw); cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, _ = ts.year_inputs(cfg, year, kw)
    ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(cfg, ph)
    S, g, rec = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93, seed=0, variant="all")
    kw_ctrl = dict(grp=g, feeder=g // 3, heads=heads, metered=np.arange(70), report=False, rng=RNG[CTRL], margin=0.0, S=S, rho=0.0,
                   headexact=True, guard="pred", sest=None, vwlocal=None)
    acc = {x: [] for x in ("vh", "k", "vbus", "P", "Q")}
    aux = {x: [] for x in ("vh", "k", "vbus", "P", "Q")}
    rng = np.random.default_rng(year * 100 + int(kw))
    used_all, k_all = [], []
    for s in range(0, len(p), lite.CHUNK):
        sl = slice(s, s + lite.CHUNK)
        r, used, k = lite.control(cfg, p[sl], q[sl], pv[sl], ph, **kw_ctrl)
        for x, y in collect(r, ph, k).items():
            acc[x].append(y)
        used_all.append(used); k_all.append(k)
    for variant in ("unity", "perturbed"):
        for s, (used, kc) in zip(range(0, len(p), lite.CHUNK), zip(used_all, k_all)):
            sl = slice(s, s + lite.CHUNK)
            k = np.ones_like(kc) if variant == "unity" else np.clip(kc + rng.uniform(-0.04, 0.04, kc.shape), 0.9, 1.1)
            r = ts.run(cfg, p[sl], q[sl], used, k)
            for x, y in collect(r, ph, k).items():
                aux[x].append(y)
    meta = dict(phase=ph.astype(np.int8), feeder=np.array([h["feeder"] for h in cfg["houses"]], np.int8),
                tap=np.array([h["tap"] for h in cfg["houses"]], np.int16))
    out = {x: np.concatenate(y).astype(np.float32) for x, y in acc.items()}
    np.savez_compressed(f, **out, **meta, dur=dur.astype(np.float32), learn_map_accuracy=np.float32(rec["map_accuracy"]))
    outa = {x: np.concatenate(y).astype(np.float32) for x, y in aux.items()}
    np.savez_compressed(fa, **outa, **meta, dur=np.concatenate([dur, dur]).astype(np.float32))
    print("saved", f.name, "vmax %.1f vmin %.1f" % (out["vh"].max(), out["vh"].min()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025])
    ap.add_argument("--kw", type=float, nargs="+", default=[8, 12, 16])
    ap.add_argument("--out", default="")                      # the job queue appends --out (unused)
    a = ap.parse_args()
    for year in a.years:
        for kw in a.kw:
            one(year, kw)


if __name__ == "__main__":
    main()
