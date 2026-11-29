"""Learning the sensitivity matrix S[i, j] (volts at home i per watt of PV at home j) from reported data only.

What the controller is given (no network model, no home load measurements):
  homes     the voltage of every home and the output of every inverter, one reading per 15-min step
  station   the bus voltage and the real power into each feeder phase (9 values)
Commissioning: for `days` days every inverter runs at `base` of its available output, and in each step each inverter is
independently switched off with probability 0.5 (a random probing pattern, so that homes can be told apart although
their PV follows the same sun). At every step the base is the largest of 0.6, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05 that keeps
every home inside 216-252 V at that step (the controller sees every home voltage, so it can choose this itself): the
probing is strong in the morning and afternoon and gentle around noon. The record gives the mean base over daylight
and whether every daylight step stayed in the band (learn_in_band). With a regulator, the
regulator keeps working during commissioning (set from the home voltages as in normal operation), and the change of
the station bus voltage is one more input of the fit.
Fit: differences between consecutive daylight steps. For every home i, ridge regression of the voltage change on the
changes of the inverter outputs and of the nine feeder-phase loads (station power plus the group's inverter output),
which absorbs most of the effect of the unmeasured household loads.
Reading errors are added before the fit: normal noise of `noise_v` volts on each voltage reading and 1 % on each
inverter power reading. The household load changes between steps are the real ones of the input year.

Usage: python learn_s.py B1 --kw 16 --adopt 0.5 --seed 1 --days 3 7 14 28 --noise 0 0.2 0.5 1.2 [--pf 0.9]
Prints the error of the learned matrix against the matrix taken from the plant by perturbation (lite.sensitivity).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite  # noqa: E402
from lite import ts, ex, M, feeder_groups, Network  # noqa: E402


BASES = (0.6, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.0)   # 0: no probing in a step where even 5 % would leave the band
KCS = (1.0, 0.96, 0.93, 0.90)


def probe_data(cfg, p, q, pv, ph, grp, heads, days, kc=1.0, seed=0, start_day=0, deaf=None):
    """True voltages, inverter outputs and feeder-phase loads over the commissioning days, and the base used.
    kc = 1 means no regulator, any other value lets the daylight ratio be chosen from KCS."""
    rng = np.random.default_rng(1000 + seed)
    sl = slice(96 * start_day, 96 * (start_day + days))
    pp, qq, pa = p[sl], q[sl], pv[sl]
    on = rng.random(pa.shape) >= 0.5
    if deaf is not None:                                        # inverters that ignore the probing commands
        on[:, deaf] = True
    day = pa.max(axis=1) > 0
    seen = np.ones(pa.shape, bool)
    # probing amplitude per step: the largest base output fraction that keeps every home inside 216-252 V at that step
    # (the controller sees every home voltage, so it lowers the amplitude where the margin is small, around noon)
    runs = []
    for base in BASES:
        k = np.ones((len(pp), 3))
        r = ts.run(cfg, pp, qq, pa * base * on, k)
        if kc != 1.0:
            for _ in range(3):
                k = lite.regulate_seen(ts.house_v(r, ph), seen, ph, k, 0.10, 1.0, "lower")
                r = ts.run(cfg, pp, qq, pa * base * on, k)
        v = ts.house_v(r, ph)
        ok = (v.max(axis=1) <= ts.VMAX + 1e-6) & (v.min(axis=1) >= ts.VMIN - 1e-6)
        runs.append((base, r, v, ok, k))
    pick = np.full(len(pp), len(runs) - 1)
    for i in range(len(runs) - 1, -1, -1):
        pick = np.where(runs[i][3], i, pick)
    keys = ["pv_actual_W", "node_voltage", "edge_current"]
    r = {x: np.stack([runs[pick[t]][1][x][t] for t in range(len(pp))]) for x in keys}
    v = np.stack([runs[pick[t]][2][t] for t in range(len(pp))])
    base_t = np.array([runs[i][0] for i in pick])
    in_band = bool(np.all([runs[pick[t]][3][t] for t in np.flatnonzero(day)]))
    base = float(np.round(np.mean(base_t[day]), 3))           # mean probing base over the daylight steps
    out = r["pv_actual_W"]
    c = Network(cfg)
    bus = r["node_voltage"][:, c.child[0], :]
    vb = bus[:, :3] - bus[:, 3:4]
    feeder_w = np.stack([np.real(vb * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1)   # (T, feeder, phase) into the feeder
    pv_g = np.stack([out[:, grp == g].sum(axis=1) for g in range(9)], axis=1)
    load_g = feeder_w.reshape(len(v), 9) + pv_g
    pair = day[:-1] & day[1:]
    v = np.where(day[:, None], v, np.nan)                      # only daylight readings are used and reported
    return v, out, load_g, (base, in_band, np.abs(vb)), pair


def fit(v, out, load_g, pair, noise_v=0.0, noise_p=0.01, seed=0, lam=1e-3, bus=None):
    """Ridge fit on consecutive-step differences. Returns S (70 x 70, volts per watt, zero for homes without PV)."""
    rng = np.random.default_rng(2000 + seed)
    v = np.nan_to_num(v, nan=0.0)                               # night rows are not in `pair`
    vm = v + rng.normal(0.0, noise_v, v.shape) if noise_v > 0 else v
    om = out * (1 + rng.normal(0.0, noise_p, out.shape))
    js = np.flatnonzero(out.max(axis=0) > 0)
    dv = np.diff(vm, axis=0)[pair]
    x = np.concatenate([np.diff(om[:, js], axis=0)[pair], np.diff(load_g, axis=0)[pair]], axis=1) / 1e3   # kW
    if bus is not None:
        x = np.concatenate([x, np.diff(bus, axis=0)[pair]], axis=1)                                         # V
    a = x.T @ x
    w = np.linalg.solve(a + lam * np.trace(a) / len(a) * np.eye(len(a)), x.T @ dv)   # (features, 70)
    S = np.zeros((70, 70))
    S[:, js] = w[:len(js)].T / 1e3
    return S, int(pair.sum())


def learned(cfg, p, q, pv, ph, grp, heads, days, noise_v, kc=1.0, seed=0):
    """Learned S and a record of the commissioning (base output, samples, highest and lowest home voltage)."""
    v, out, load_g, (base, in_band, bus), pair = probe_data(cfg, p, q, pv, ph, grp, heads, days, kc=kc, seed=seed)
    S, n = fit(v, out, load_g, pair, noise_v=noise_v, seed=seed, bus=bus)
    return S, {"learn_base": base, "learn_in_band": in_band, "learn_samples": n, "learn_vmax_V": round(float(np.nanmax(v)), 2), "learn_vmin_V": round(float(np.nanmin(v)), 2)}


def errors(S, S0):
    js = np.flatnonzero(np.abs(S0).max(axis=0) > 0)
    a, b = S[:, js], S0[:, js]
    big = b >= 0.1 * np.diag(S0)[js][None, :]                   # the entries the control rule uses
    return {"rel_rms_all": float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean())),
            "rel_rms_used": float(np.sqrt(((a - b)[big] ** 2).mean() / (b[big] ** 2).mean())),
            "corr": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
            "self_rel_err_median": float(np.median(np.abs(np.diag(S)[js] / np.diag(S0)[js] - 1))),
            "influence_set_agreement": float((((a >= 0.1 * np.diag(S)[js][None, :]) == big)).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--kw", type=float, default=16)
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pf", type=float, default=1.0)
    ap.add_argument("--days", nargs="+", type=int, default=[3, 7, 14, 28])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.0, 0.2, 0.5, 1.2])
    ap.add_argument("--kc", type=float, default=1.0, help="1 = no regulator, any other value = regulator working during commissioning")
    ap.add_argument("--out")
    a = ap.parse_args()
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}.json"
    ex.STATE["tan"] = float(np.tan(np.arccos(a.pf))) if 0 < a.pf < 1 else 0.0
    cfg = ts.load_network(a.kw); cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, a.kw)
    ex.STATE["ph"] = ph
    feeder, heads, grp = feeder_groups(cfg, ph)
    if a.adopt < 1:
        has = np.zeros(70, bool)
        has[np.random.default_rng(a.seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
        pv = pv * has[None, :]
    S0 = lite.sensitivity(cfg, p, q, pv, ph)
    for days in a.days:
        v, out, load_g, (base, in_band, bus), pair = probe_data(cfg, p, q, pv, ph, grp, heads, days, kc=a.kc, seed=a.seed)
        for nv in a.noise:
            S, n = fit(v, out, load_g, pair, noise_v=nv, seed=a.seed, bus=bus)
            row = {"net": a.net, "kw": a.kw, "adopt": a.adopt, "seed": a.seed, "pf": a.pf, "days": days, "noise_v": nv, "samples": n,
                   "kc": a.kc, "base": base, "in_band": in_band, "vmax_commissioning_V": round(float(np.nanmax(v)), 1), "vmin_commissioning_V": round(float(np.nanmin(v)), 1), **{k: round(x, 4) for k, x in errors(S, S0).items()}}
            print(json.dumps(row), flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
