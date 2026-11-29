"""The averaged-model EMT cases on the FINAL design (T63/T32/T33 rerun, 28 November 2026).

scenarios.py and emt.py unchanged, run with three substitutions:
  network     Models/Baselines/networks/B2.json (the strong network of the final report) instead of the B1 benchmark
  base        433 V (EMT_VLL=433: the 11/0.433 kV transformer's no-load voltage; the island converter still targets 240 V)
  operating   the snapshot's PV output and regulator ratio come from the final controller (lite.control with the
  point       table and feeder-phase map learned by learn_s2.py from 2021's first 7 days, --design V --K 70 --margins 0
              --fix 1 --rho 0 --headexact 1 --guard pred, Tier 1 regulator +/-10 %) at that 15-minute step, instead of
              the earlier controller (tier1_study 'taogrid_l1t2')
  PV size     --kw (16 by default, 8 as a second run) for every scenario, instead of 8 kWp (10 kWp for S6)
Scenarios as scenarios.py: S1 tap step at sunny noon, S2a/S2b regulator bypass (without / with the inverters' fast
local limit), S3 upstream 11 kV loss at the evening peak and island formation, S4 island fault with the island setting
group, S4g the same with the grid group, S5 resynchronisation and reclosure, S6 grid-connected end fault (PV blinding).
Results: Models/Design_433V/results/hd90/emt_final_B2B_<kw>kWp/<scenario>.json (and traces), collected by
hd90_emt.py --collect into results/hd90/emt_final_B2B.json.

--dur D runs the 3-second cases (S1, S2a, S2b) for D seconds (results in emt_final_B2B_<kw>kWp_<D>s).
Usage: python hd90_emt.py --kw 16 S1 S2a S2b S3 S4 S4g S5 S6      python hd90_emt.py --collect
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "Design_433V" / "results" / "hd90"

if "--collect" in sys.argv:
    out = {"note": __doc__.split("\n\n")[0].replace("\n", " "), "runs": {}}
    for d in sorted(RES.glob("emt_final_B2B_*kWp*")):
        if not d.is_dir():
            continue
        out["runs"][d.name.replace("emt_final_B2B_", "")] = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.glob("S*.json"))}
    (RES / "emt_final_B2B.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("collected", {k: list(v) for k, v in out["runs"].items()})
    sys.exit(0)

args = sys.argv[1:]
if "--out" in args:                                   # the job queue appends --out
    i = args.index("--out"); del args[i:i + 2]
KW = 16.0
if "--kw" in args:
    i = args.index("--kw"); KW = float(args[i + 1]); del args[i:i + 2]
DUR = None
if "--dur" in args:                                    # S1/S2: run this long instead of scenarios.py's 3 s
    i = args.index("--dur"); DUR = float(args[i + 1]); del args[i:i + 2]
TAG = f"emt_final_B2B_{KW:g}kWp" + (f"_{DUR:g}s" if DUR else "")
os.environ["EMT_VLL"] = "433"
os.environ["EMT_OUT"] = str(RES / TAG)
(RES / TAG).mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE))
import emt  # noqa: E402
sys.path.insert(0, str(HERE.parent / "Design_433V"))
import lite  # noqa: E402
import learn_s2  # noqa: E402
from lite import ts, ex, feeder_groups, RNG  # noqa: E402

ts.NETWORK = HERE.parent / "Baselines" / "networks" / "B2.json"
ex.STATE["tan"] = 0.0
_LEARNED = {}


def final_snapshot(kw, year, index, mode=None):
    """emt.snapshot with the final controller's operating point at this step (kw replaced by --kw)."""
    kw = KW
    cfg = ts.load_network(kw)
    cfg["source_line_V"] = float(emt.V0 * np.sqrt(3))
    p, q, pv, dur, ph, times = ts.year_inputs(cfg, year, kw)
    ex.STATE["ph"] = ph
    if (kw, year) not in _LEARNED:
        _, heads, grp = feeder_groups(cfg, ph)
        S, g, rec = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93, seed=0, variant="all")
        _LEARNED[(kw, year)] = (S, g, heads, rec)
    S, g, heads, rec = _LEARNED[(kw, year)]
    sl = slice(index, index + 1)
    r, used, k = lite.control(cfg, p[sl], q[sl], pv[sl], ph, grp=g, feeder=g // 3, heads=heads, metered=np.arange(70), report=False,
                              rng=RNG["reg_l1t"], margin=0.0, S=S, rho=0.0, headexact=True, guard="pred", sest=None, vwlocal=None)
    v = r["node_voltage"][0]
    from powerflow import Network as PFNet
    c = PFNet(cfg)
    vh = np.array([v[c.hnode[h], ph[h]] - v[c.hnode[h], 3] for h in range(70)])
    P = p[index, np.arange(70), ph]; Q = q[index, np.arange(70), ph]
    Sx = P + 1j * Q
    zload = np.where(np.abs(Sx) > 1, np.abs(vh) ** 2 / np.conj(np.where(np.abs(Sx) > 1, Sx, 1)), 1e6)
    return {"cfg": cfg, "i_edges": r["edge_current"][0], "zload": zload, "pv_used": used[0], "k": k[0], "vh": vh, "v": v, "time": str(times[index]),
            "P": P, "Q": Q, "pv_rated": np.full(70, kw * 1000 / emt.V0), "learn_map_accuracy": rec["map_accuracy"]}


emt.snapshot = final_snapshot
if DUR:
    _run_orig = emt.Sim.run

    def _run_long(self, T, *a_, **k_):
        return _run_orig(self, DUR if abs(T - 3.0) < 1e-9 else T, *a_, **k_)
    emt.Sim.run = _run_long
import scenarios  # noqa: E402

if __name__ == "__main__":
    fns = {"S1": scenarios.s1, "S2a": lambda: scenarios.s2(False), "S2b": lambda: scenarios.s2(True), "S3": scenarios.s3,
           "S4": lambda: scenarios.s4("island"), "S4g": lambda: scenarios.s4("grid"), "S5": scenarios.s5, "S6": scenarios.s6}
    for name in args:
        t0 = time.time(); fns[name](); print(f"{name} ({time.time() - t0:.0f} s)", flush=True)
