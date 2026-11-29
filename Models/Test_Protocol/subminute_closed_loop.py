"""T30 closed loop: the stepped regulator under measured 1-second cloud transients.

subminute_check.py showed that community PV can rise by 30-40 % within 60 s when a cloud clears, which would move
the highest home by 9-17 V. Whether that becomes an overvoltage depends on what L2 did while the cloud was there.
This test runs the benchmark power flow every second with L2 updating every 60 s, for two tap policies:

  nearest   the current rule: at every update choose the feasible step nearest to 1 (it steps back up as soon
            as a cloud lowers the voltages)
  hold      fast down, slow up: a lower step is applied at once, a higher step only when the lower limit needs
            it or when the higher step has stayed feasible at every update for 15 min

Data: NREL/NLR Oahu Solar Measurement Grid 1-s GHI, 60 days (Nov 2010, Apr 2011), 09:00-15:00 HST. Each home
takes the irradiance of one of the 17 sensors in turn along its feeder (spatial diversity similar to a 1 km
area). Loads: benchmark 2025 15-minute series of the same day of year and time. 4 kWp per home, regulation
only (no curtailment needed at 4 kWp). Regulator +/-10 % in 2.5 % steps, 1 V allowance (+0.5 V at the lower
limit), ideal measurement at each update.

Output: results/subminute_closed_loop.json and a row in results/extra_tests.jsonl
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "Research" / "Public_Data_Oahu_1s" / "raw"
T1 = HERE.parent / "Tier1_Validation"
sys.path.insert(0, str(T1)); sys.path.insert(0, str(T1 / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402

GHI_COLS = [4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22]
STEPS = 1 + 0.025 * np.arange(-4, 5)
UPDATE = 60
HOLD = 15 * 60
KW = 4.0
MARGIN = 1.0


def days():
    for z in sorted(RAW.glob("*.zip")):
        with zipfile.ZipFile(z) as f:
            for name in sorted(f.namelist()):
                a = np.loadtxt(io.TextIOWrapper(f.open(name)), delimiter=",")
                if a.shape[0] < 40000:
                    continue
                hhmm = a[:, 3]
                sel = (hhmm >= 900) & (hhmm < 1500)
                g = np.clip(a[sel][:, GHI_COLS], 0, None)
                doy = int(a[0, 2])
                yield name, doy, g[: 6 * 3600]


def feasible(vh, ph, kcur):
    """Per phase: the feasible steps (bool over STEPS) for the voltages vh measured at ratio kcur."""
    out = []
    for a in range(3):
        m = ph == a
        vmax = vh[m].max() / kcur[a]; vmin = vh[m].min() / kcur[a]
        hi = (ts.VMAX - MARGIN) / vmax; lo = (ts.VMIN + MARGIN + 0.5) / vmin
        out.append((STEPS <= hi) & (STEPS >= lo))
    return out


def choose(feas, kcur, policy, held):
    knew = kcur.copy()
    for a in range(3):
        f = feas[a]
        cur = int(np.argmin(np.abs(STEPS - kcur[a])))
        if not f.any():
            knew[a] = STEPS[0]
            held[a] = 0
            continue
        near = int(np.where(f, np.abs(STEPS - 1), np.inf).argmin())
        if policy == "nearest" or near < cur:
            knew[a] = STEPS[near]; held[a] = 0
        elif near > cur:
            if not f[cur]:                       # current step violates the lower limit: raise at once
                knew[a] = STEPS[np.flatnonzero(f).min()]; held[a] = 0
            else:
                held[a] += UPDATE
                if held[a] >= HOLD:
                    knew[a] = STEPS[cur + 1]; held[a] = 0
        else:
            held[a] = 0
    return knew


def run_day(cfg, ph, g, doy, policy, ratio, p15, q15):
    n = g.shape[0]
    sensor = np.array([i % g.shape[1] for i in range(70)])
    pv = g[:, sensor] * ratio * KW                                        # W per home
    t15 = (9 * 4 + np.arange(n) // 900).astype(int)                       # 15-min index within the day
    base = (doy - 1) * 96
    p = np.zeros((n, 70, 3)); q = np.zeros((n, 70, 3))
    p[:, np.arange(70), ph] = p15[base + t15]; q[:, np.arange(70), ph] = q15[base + t15]
    k = np.ones(3); held = np.zeros(3)
    for _ in range(3):                                                    # settle the 09:00 starting step
        r = ts.run(cfg, p[:1], q[:1], pv[:1], k[None, :])
        k = choose(feasible(ts.house_v(r, ph)[0], ph, k), k, "nearest", held)
    V = np.empty((n, 70)); changes = 0
    for s in range(0, n, UPDATE):
        sl = slice(s, min(s + UPDATE, n))
        r = ts.run(cfg, p[sl], q[sl], pv[sl], np.tile(k, (sl.stop - sl.start, 1)))
        vh = ts.house_v(r, ph)
        V[sl] = vh
        knew = choose(feasible(vh[-1], ph, k), k, policy, held)
        changes += int((np.abs(knew - k) > 1e-9).sum()); k = knew
    m10 = V[: (n // 600) * 600].reshape(-1, 600, 70).mean(axis=1)          # IEC 61000-4-30 10-min aggregation
    return {"over_s": int((V > ts.VMAX + 1e-8).any(axis=1).sum()), "under_s": int((V < ts.VMIN - 1e-8).any(axis=1).sum()),
            "vmax": float(V.max()), "vmin": float(V.min()), "trip264_s": int((V > 264.0).any(axis=1).sum()),
            "over10_windows": int((m10 > ts.VMAX + 1e-8).any(axis=1).sum()),
            "under10_windows": int((m10 < ts.VMIN - 1e-8).any(axis=1).sum()), "windows": int(len(m10)),
            "max10": float(m10.max()), "min10": float(m10.min()), "tap_changes": changes}


def main():
    cfg = ts.load_network(KW)
    d = np.load(T1 / "inputs" / "hybrid_2025_15min.npz")
    ph = np.array(["ABC".index(h["phase"]) for h in cfg["houses"]])
    p15, q15 = d["load_household_W"], d["load_Q095_var"]
    gm = d["ghi_Wm2"] > 200
    ratio = float(np.median(d["SB4_NS_ac_unit_W"][gm] / 4.0 / d["ghi_Wm2"][gm]))   # W per kWp per W/m2
    res = {pol: {"seconds": 0, "days": 0} for pol in ("nearest", "hold")}
    for name, doy, g in days():
        for pol in res:
            d1 = run_day(cfg, ph, g, doy, pol, ratio, p15, q15)
            R = res[pol]
            R["seconds"] += g.shape[0]; R["days"] += 1
            for k, v in d1.items():
                if k in ("vmax", "max10"):
                    R[k] = max(R.get(k, -1e9), v)
                elif k in ("vmin", "min10"):
                    R[k] = min(R.get(k, 1e9), v)
                else:
                    R[k] = R.get(k, 0) + v
            print(name, pol, d1, flush=True)
    for pol, R in res.items():
        R["over_share_pct"] = 100 * R["over_s"] / R["seconds"]; R["under_share_pct"] = 100 * R["under_s"] / R["seconds"]
    (HERE / "results" / "subminute_closed_loop.json").write_text(json.dumps(res, indent=1))
    row = {"test": "subminute_closed_loop", "kw": KW, **{f"{pol}_{k}": v for pol, R in res.items() for k, v in R.items()}}
    with open(HERE / "results" / "extra_tests.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
