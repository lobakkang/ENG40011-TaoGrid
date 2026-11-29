"""Estimate the voltages of homes whose L1 unit is not reporting, from the station measurements and the homes that
are still reporting. Data from gen_data.py. Train 2021-2023, validate 2024, test 2025, PV sizes 4/6/8/10 kWp.

Inputs available to L2 at each 15-min step:
  station: LV bus voltage per phase (3), regulator ratio (3), feeder-head P and Q per feeder and phase (9 + 9),
  installed PV size; reporting homes: their voltages, and a mask saying which homes report.
Outage patterns: (R) random homes missing, share drawn from 5-50 %; (G) one whole feeder-phase group missing
(the 7-8 homes on one phase of one feeder, e.g. a failed communication segment) plus up to 10 % random homes.

Estimators
  interp   physics baseline: along each feeder phase, linear interpolation in tap position between the nearest
           reporting homes upstream and downstream, anchored at the bus voltage at position 0; beyond the last
           reporting home the last value is held
  ridge    linear regression on the same inputs as the MLP
  mlp      4-layer perceptron (GPU), trained on random outage patterns
Scores on missing homes only: MAE, RMSE, 99th percentile and maximum absolute error, and the error of the
estimated per-phase maximum and minimum voltage (what the regulator setpoint depends on).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
TAG = os.environ.get("VEST_TAG", "")          # e.g. _B2: data_B2/, vest_mlp_v2_B2.pt, vest_v2_B2.json
DATA = HERE / f"data{TAG}"
REP = HERE / "reports"
REP.mkdir(exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KWS = tuple(int(x) for x in os.environ.get("VEST_KWS", "4,6,8,10").split(","))
AUX = os.environ.get("VEST_AUX", "1") == "1"   # B2 Tier 1a has no regulator, so no unsettled-ratio states
V0 = 240.0


def load(years, aux=True):
    """aux adds the unsettled-regulator states from gen_data.py --aux (flag returned as src: 0 settled, 1 aux)."""
    parts = []
    for y in years:
        for kw in KWS:
          for suffix in (("", "_aux") if aux else ("",)):
            d = np.load(DATA / f"vest_{y}_{kw:g}{suffix}.npz")
            n = len(d["vh"])
            station = np.concatenate([(d["vbus"] - V0) / 10, (d["k"] - 1) * 10, d["P"].reshape(n, 9) / 5e4,
                                      d["Q"].reshape(n, 9) / 5e4, np.full((n, 1), kw / 10, np.float32)], axis=1)
            parts.append((station.astype(np.float32), d["vh"].astype(np.float32), d["vbus"].astype(np.float32),
                          np.full(n, kw, np.float32), np.full(n, y, np.int16), np.full(n, int(bool(suffix)), np.int8)))
    meta = np.load(DATA / f"vest_{years[0]}_{KWS[0]:g}.npz")
    st, vh, vb, kw, yr, src = (np.concatenate([p[i] for p in parts]) for i in range(6))
    return st, vh, vb, kw, yr, src, meta["phase"].astype(int), meta["feeder"].astype(int), meta["tap"].astype(int)


def groups(phase, feeder):
    return [np.flatnonzero((feeder == f) & (phase == a)) for f in (1, 2, 3) for a in range(3)]


def make_masks(n, phase, feeder, rng, kind="mixed"):
    """Returns report mask (n, 70): True = home reports."""
    m = np.ones((n, 70), bool)
    grp = groups(phase, feeder)
    use_g = rng.random(n) < (0.3 if kind == "mixed" else (1.0 if kind == "group" else 0.0))
    share = np.where(use_g, rng.uniform(0, 0.10, n), rng.uniform(0.05, 0.5, n))
    m &= rng.random((n, 70)) >= share[:, None]
    gi = rng.integers(0, len(grp), n)
    for j in np.flatnonzero(use_g):
        m[j, grp[gi[j]]] = False
    return m


def interp_estimate(vh, vbus, mask, phase, feeder, tap):
    """Physics baseline. Positions are tap indices along each feeder (tap 0 = station bus)."""
    est = vh.copy()
    pos = tap - np.array([{1: 1, 2: 25, 3: 48}[f] for f in feeder])  # 1..24 along each feeder
    for f in (1, 2, 3):
        for a in range(3):
            idx = np.flatnonzero((feeder == f) & (phase == a))
            idx = idx[np.argsort(pos[idx])]
            x = pos[idx].astype(float)
            for t in range(len(vh)):
                rep = mask[t, idx]
                miss = ~rep
                if not miss.any():
                    continue
                xs = np.concatenate([[0.0], x[rep]]); ys = np.concatenate([[vbus[t, a]], vh[t, idx[rep]]])
                est[t, idx[miss]] = np.interp(x[miss], xs, ys)  # holds the last value beyond the last reporter
    return est


class MLP(nn.Module):
    def __init__(self, n_in, n_out=70, hid=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, n_out))

    def forward(self, x):
        return self.net(x)


def inputs(st, vh, mask):
    vn = (vh - V0) / 10
    return np.concatenate([st, np.where(mask, vn, 0.0), mask.astype(np.float32)], axis=1).astype(np.float32)


def train_mlp(st, vh, phase, feeder, st_v, vh_v, epochs=60, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    St, Vt = torch.tensor(st, device=DEV), torch.tensor((vh - V0) / 10, device=DEV)
    mv = make_masks(len(vh_v), phase, feeder, np.random.default_rng(99))
    Xv = torch.tensor(inputs(st_v, vh_v, mv), device=DEV); Yv = torch.tensor((vh_v - V0) / 10, device=DEV)
    Mv = torch.tensor(~mv, device=DEV)
    net = MLP(Xv.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(vh) // 1024 + 1))
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(vh), device=DEV)
        masks = torch.tensor(make_masks(len(vh), phase, feeder, rng), device=DEV)
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            m = masks[b]
            x = torch.cat([St[b], torch.where(m, Vt[b], 0.0), m.float()], dim=1)
            pred = net(x)
            w = 1.0 + 3.0 * (~m).float()  # emphasise the missing homes
            loss = (w * (pred - Vt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(Xv[i:i + 8192]) for i in range(0, len(Xv), 8192)])
            mae = float((pv - Yv).abs()[Mv].mean() * 10)
        print(f"  epoch {ep + 1} val MAE on missing homes {mae:.3f} V", flush=True)
        if mae < best - 1e-4:
            best, bad, state = mae, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state); net.eval()
    return net


def mlp_predict(net, st, vh, mask):
    X = torch.tensor(inputs(st, vh, mask), device=DEV)
    with torch.no_grad():
        p = torch.cat([net(X[i:i + 8192]) for i in range(0, len(X), 8192)]).cpu().numpy()
    est = p * 10 + V0
    return np.where(mask, vh, est)  # reporting homes keep their measured value


def score(true, est, mask, phase):
    miss = ~mask
    e = (est - true)[miss]
    out = {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
           "p99_abs": float(np.percentile(np.abs(e), 99)), "max_abs": float(np.max(np.abs(e))), "n": int(miss.sum())}
    emax, emin = [], []
    for a in range(3):
        m = phase == a
        affected = miss[:, m].any(axis=1)
        emax.append((est[:, m].max(1) - true[:, m].max(1))[affected])
        emin.append((est[:, m].min(1) - true[:, m].min(1))[affected])
    emax, emin = np.concatenate(emax), np.concatenate(emin)
    out.update({"phase_max_mae": float(np.mean(np.abs(emax))), "phase_max_underest_p99": float(np.percentile(-emax, 99)),
                "phase_min_mae": float(np.mean(np.abs(emin))), "phase_min_overest_p99": float(np.percentile(emin, 99))})
    return out


def main():
    t0 = time.time()
    st, vh, vb, kw, yr, src, phase, feeder, tap = load([2021, 2022, 2023, 2024, 2025], aux=AUX)
    tr, va = yr <= 2023, yr == 2024
    te = (yr == 2025) & (src == 0)   # scored on settled states, as in the first version
    net = train_mlp(st[tr], vh[tr], phase, feeder, st[va], vh[va])
    torch.save(net.state_dict(), REP / f"vest_mlp_v2{TAG}.pt")
    rng = np.random.default_rng(1)
    m_tr = make_masks(int(tr.sum()), phase, feeder, rng)
    ridge = Ridge(alpha=1.0).fit(inputs(st[tr], vh[tr], m_tr), (vh[tr] - V0) / 10)
    res = {"train_rows": int(tr.sum()), "test_rows": int(te.sum())}
    for kind in ("random", "group"):
        m = make_masks(int(te.sum()), phase, feeder, np.random.default_rng(7), kind=kind)
        true = vh[te]
        ests = {"interp": interp_estimate(true, vb[te], m, phase, feeder, tap),
                "ridge": np.where(m, true, ridge.predict(inputs(st[te], true, m)) * 10 + V0),
                "mlp": mlp_predict(net, st[te], true, m)}
        res[kind] = {}
        for name, e in ests.items():
            res[kind][name] = {"all": score(true, e, m, phase)}
            for k in KWS:
                sel = kw[te] == k
                res[kind][name][f"{k}kWp"] = score(true[sel], e[sel], m[sel], phase)
            s = res[kind][name]["all"]
            print(f"{kind:6s} {name:6s} MAE {s['mae']:.3f} V  RMSE {s['rmse']:.3f}  p99 {s['p99_abs']:.2f}  max {s['max_abs']:.2f}  "
                  f"phase-max MAE {s['phase_max_mae']:.3f}  phase-max underestimate p99 {s['phase_max_underest_p99']:.2f} V", flush=True)
    res["runtime_s"] = round(time.time() - t0)
    (REP / f"vest_v2{TAG}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
