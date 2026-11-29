"""Best communication-free alternative to the L1-L2 link: local regulator plus local inverter droop.

Question answered: can the community link be replaced by droop control alone?

Case ldc_vw (no house measurements reach the station, no export limits are sent to the homes)
  station   series regulator in load-dependent mode (line-drop compensation, as in A. Eberle LVRSys):
            per phase, estimate the feeder-end voltage from the local voltage and the phase current
            through an impedance Z, then choose one of nine 2 % steps (+/-8 %) that centres the estimate
  homes     every inverter applies a Volt-Watt droop on its own terminal voltage tuned to the 252 V limit:
            100 % output up to 246 V, linear to 0 % at 252 V
  The two act together: the regulator ratio and the droop outputs are iterated to a joint operating point.
  Z is taken from the two values the stand-alone ldc case chose (0.08 and 0.12 ohm), best kept
  (score: home-hours above 252 V plus 70 x community hours below 216 V), which favours this alternative.

Usage: ../AI_Data_Pipeline/.venv/Scripts/python no_comms_study.py [--years 2025] [--kw 4 5 8] [--z 0.08 0.12]
       (needs the numba-compiled solver of that environment, otherwise about 100 times slower)
Output: results/no_comms.jsonl (one line per year and size, metrics as tier1_study.metrics plus per-home
        curtailment spread)
"""
import argparse
import json
import time

import numpy as np

import tier1_study as t1
from powerflow import Network

ZS = (0.08, 0.12)  # the stand-alone ldc sweep chose 0.08 or 0.12 ohm in every year and size
_base_simulate = t1.simulate


def ldc_vw(cfg, p, q, pv, ph, ldc_z):
    """Joint regulator-droop operating point. Time steps are independent, so after a first pass over the whole
    chunk only daylight steps are iterated, and each step stops once its own droop outputs have converged."""
    T = len(p)
    c = Network(cfg)
    steps = np.arange(-0.08, 0.0801, 0.02)
    root = np.flatnonzero(c.parent == 0)
    k = np.ones((T, 3))
    frac = np.ones_like(pv)

    def ldc_update(rows):
        for _ in range(2):
            r = t1.run(cfg, p[rows], q[rows], pv[rows] * frac[rows], k[rows])
            i = r["edge_current"][:, root, :3].sum(axis=1)
            v_reg = c.source[:3][None, :] * k[rows]
            v_end = np.abs(v_reg - ldc_z * i)
            want = (t1.VMIN + t1.VMAX) / 2 / (v_end / k[rows])
            idx = np.abs(want[:, :, None] - (1 + steps)[None, None, :]).argmin(axis=2)
            k[rows] = 1 + steps[idx]

    ldc_update(np.arange(T))
    day = np.flatnonzero(pv.max(axis=1) > 0)
    for outer in range(3):  # outer loop: regulator <-> droop
        if outer:
            ldc_update(day)
        frac[day] = t1.vw_settle(lambda rows, f: t1.house_v(t1.run(cfg, p[day[rows]], q[day[rows]], pv[day[rows]] * f,
                                                                    k[day[rows]]), ph),
                                 frac[day], t1.VMAX - 6.0, t1.VMAX)
    r = t1.run(cfg, p, q, pv * frac, k)
    return r, pv * frac, k


def simulate(cfg, p, q, pv, ph, mode, **kw):
    if mode == "ldc_vw":
        return ldc_vw(cfg, p, q, pv, ph, kw["ldc_z"])
    return _base_simulate(cfg, p, q, pv, ph, mode, **kw)


t1.simulate = simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2025])
    ap.add_argument("--kw", nargs="+", type=float, default=[4, 5, 8])
    ap.add_argument("--z", nargs="+", type=float, default=list(ZS), help="line-drop impedances to try (ohm)")
    ap.add_argument("--tag", default="", help="suffix for the log name when several processes run in parallel")
    a = ap.parse_args()
    out = t1.HERE / "results" / "no_comms.jsonl"
    for year in a.years:
        for kw in a.kw:
            cfg = t1.load_network(kw)
            p, q, pv, dur, ph, _ = t1.year_inputs(cfg, year, kw)
            t0 = time.time()
            best = None
            for z in a.z:
                r, k = t1.chunked(cfg, p, q, pv, ph, "ldc_vw", ldc_z=z)
                m = t1.metrics(r, pv, None, dur, ph)
                score = m["ov_house_h"] + 70 * m["uv_community_h"]
                print(year, kw, z, round(m["ov_community_h"], 2), round(m["uv_community_h"], 2),
                      m["pv_delivered_MWh"], flush=True)
                if best is None or score < best[0]:
                    best = (score, z, r, m, k)
            _, z, r, m, k = best
            e_av = (pv * dur[:, None]).sum(axis=0)
            e_used = (r["pv_actual_W"] * dur[:, None]).sum(axis=0)
            cut = 100 * (1 - e_used / e_av)
            m.update({"year": year, "kw": kw, "mode": "ldc_vw", "ldc_ohm": z,
                      "home_curtailed_pct_min": round(float(cut.min()), 2),
                      "home_curtailed_pct_max": round(float(cut.max()), 2),
                      "ratio_min": float(k.min()), "ratio_max": float(k.max()),
                      "runtime_s": round(time.time() - t0, 1)})
            print(json.dumps(m), flush=True)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    main()
