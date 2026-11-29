"""L1 meter data validation with the voltage estimator: detect a home whose reported voltage has gone wrong.

The estimator (MLP v2, trained 2021-2024 with random homes missing) can be asked for any home's voltage as if that
home were silent ('leave one out'). A healthy meter agrees with that estimate within its noise. A drifting,
offset or stuck meter does not.

Test data: benchmark power flow 2025 (vest/data, held out), 4 and 8 kWp per home, meter noise N(0, 0.3 V).
Detector: two-sided CUSUM on the standardised residual (reported minus estimate), mean and spread of each home
calibrated on the first 4 weeks, k = 0.5. The alarm threshold h is set separately for each method so that clean
data give at most one false alarm per home-year (weeks 5-52).
Reference detector: the same CUSUM on the difference to the mean of the nearest reporting neighbours on the same
feeder and phase (one upstream, one downstream).
Faults, one per home, starting at a random time in weeks 6-48 and lasting to the year end:
  offset +1 V, offset +2 V, offset -2 V, drift +0.5 V per day, stuck (value frozen at the fault start)
Simplification: the faulty value is not fed back into the other homes' estimates.
Output: reports/anomaly_detection.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from train_vest import MLP, V0, inputs, TAG, DATA

AD_KWS = [int(x) for x in __import__("os").environ.get("VEST_AD_KWS", "4,8").split(",")]

HERE = Path(__file__).resolve().parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEEK = 7 * 96
K = 0.5
FAULTS = ("offset+1V", "offset+2V", "offset-2V", "drift+0.5V/day", "stuck")


def load(kw):
    d = np.load(DATA / f"vest_2025_{kw}.npz")
    n = len(d["vh"])
    st = np.concatenate([(d["vbus"] - V0) / 10, (d["k"] - 1) * 10, d["P"].reshape(n, 9) / 5e4,
                         d["Q"].reshape(n, 9) / 5e4, np.full((n, 1), kw / 10, np.float32)], axis=1).astype(np.float32)
    return st, d["vh"].astype(np.float32), d["phase"].astype(int), d["feeder"].astype(int), d["tap"].astype(int)


def loo(net, st, v):
    est = np.empty_like(v)
    with torch.no_grad():
        for i in range(v.shape[1]):
            m = np.ones_like(v, bool); m[:, i] = False
            X = torch.tensor(inputs(st, v, m), device=DEV)
            est[:, i] = torch.cat([net(X[j:j + 16384])[:, i] for j in range(0, len(X), 16384)]).cpu().numpy() * 10 + V0
    return est


def neighbours(v, phase, feeder, tap):
    est = np.empty_like(v)
    for i in range(v.shape[1]):
        g = np.flatnonzero((phase == phase[i]) & (feeder == feeder[i]) & (np.arange(v.shape[1]) != i))
        up = g[tap[g] < tap[i]]; dn = g[tap[g] > tap[i]]
        nb = ([up[np.argmax(tap[up])]] if len(up) else []) + ([dn[np.argmin(tap[dn])]] if len(dn) else [])
        est[:, i] = v[:, nb].mean(axis=1)
    return est


def cusum(z, h):
    """Alarm times per home (list of arrays). Two-sided, reset after an alarm."""
    T, N = z.shape
    sp = np.zeros(N); sn = np.zeros(N); al = [[] for _ in range(N)]
    for t in range(T):
        sp = np.maximum(0, sp + z[t] - K); sn = np.maximum(0, sn - z[t] - K)
        hit = np.flatnonzero((sp > h) | (sn > h))
        for i in hit:
            al[i].append(t)
        sp[hit] = 0; sn[hit] = 0
    return al


def standardise(r):
    c = r[:4 * WEEK]
    mu = np.median(c, axis=0); sd = 1.4826 * np.median(np.abs(c - mu), axis=0)
    return (r - mu) / np.maximum(sd, 0.05)


def calibrate(z, dur_years):
    for h in (4, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 50, 65, 80):
        al = cusum(z[4 * WEEK:], h)
        fa = sum(len(a) for a in al) / (z.shape[1] * dur_years)
        if fa <= 1.0:
            return h, fa
    return h, fa


def inject(v, kind, start):
    f = v.copy()
    for i, s in enumerate(start):
        if kind.startswith("offset"):
            f[s:, i] += float(kind[6:-1])
        elif kind.startswith("drift"):
            f[s:, i] += 0.5 * np.arange(len(v) - s) / 96
        else:
            f[s:, i] = v[s, i]
    return f


def main():
    rng = np.random.default_rng(2025)
    sd = torch.load(HERE / "reports" / f"vest_mlp_v2{TAG}.pt", map_location=DEV)
    net = MLP(sd["net.0.weight"].shape[1]).to(DEV); net.load_state_dict(sd); net.eval()
    out = {}
    for kw in AD_KWS:
        st, vh, phase, feeder, tap = load(kw)
        v = vh + rng.normal(0, 0.3, vh.shape).astype(np.float32)
        T = len(v); years = (T - 4 * WEEK) / (365 * 96)
        start = rng.integers(6 * WEEK, 48 * WEEK, v.shape[1])
        est_ai = loo(net, st, v)
        est_nb = neighbours(v, phase, feeder, tap)
        res = {}
        for name, est in (("estimator", est_ai), ("neighbours", est_nb)):
            r = v - est
            c = r[:4 * WEEK]; mu = np.median(c, axis=0); sdv = 1.4826 * np.median(np.abs(c - mu), axis=0)
            z = (r - mu) / np.maximum(sdv, 0.05)
            h, fa = calibrate(z, years)
            row = {"residual_sd_V": float(np.median(sdv)), "h": h, "false_alarms_per_home_year": fa}
            for kind in FAULTS:
                vf = inject(v, kind, start)
                zf = ((vf - est) - mu) / np.maximum(sdv, 0.05)
                al = cusum(zf[4 * WEEK:], h)
                delays = []
                for i, a in enumerate(al):
                    a = np.asarray(a) + 4 * WEEK
                    after = a[a >= start[i]]
                    delays.append((after[0] - start[i]) / 4 if len(after) else np.inf)   # hours
                delays = np.array(delays)
                row[kind] = {"detected_1d": float(np.mean(delays <= 24)), "detected_7d": float(np.mean(delays <= 168)),
                             "median_delay_h": float(np.median(delays)) if np.isfinite(np.median(delays)) else None}
            res[name] = row
            print(kw, name, json.dumps(row), flush=True)
        out[f"{kw}kWp"] = res
    (HERE / "reports" / f"anomaly_detection{TAG}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
