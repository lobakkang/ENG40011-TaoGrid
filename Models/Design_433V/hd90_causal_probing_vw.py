"""Causal probing with the inverters' local Volt-Watt and a 1-minute decision lag (report request, 28 November 2026).

Follows hd90_causal_probing.py (the share of each decision step is chosen only from the readings of the previous
decision step: predicted rise per kW of feeder output learned online, regulator range for Package B, margin m, load
look-back `hist`), with two changes:
  (a) local Volt-Watt (--vw 1): every inverter limits its own output on its own terminal voltage, 100 % at 251.5 V and
      0 % at 254.5 V, within the second (tier1_study.vw_settle, the curve of the design). In each solved step the
      regulator of Package B and the Volt-Watt are settled together (three rounds of regulator ratio, Volt-Watt at that
      ratio, re-solve). The controller sees the reduced outputs in its readings.
  (b) decision lag (--lag 1 or 15 minutes). Only 15-minute load and PV data exist for 2025, so with a 1-minute lag the
      load and PV of each 15-minute interval are HELD for its 15 minutes and the share is re-chosen every minute from the
      previous minute's readings. Each jump of load or PV at an interval boundary is therefore instantaneous and seen
      one minute late (pessimistic for PV, which in reality ramps within the interval).
The look-back `hist` counts 15-minute intervals (hist 8 = the last 2 hours of the day) at either lag. The learning data
are one reading per 15-minute interval, as in learn_s2.py: with a 1-minute lag, the readings of the last minute of
each interval. One 7-day pass per setting: the map is learned from the first two days inside the pass (as learn_s2.py,
whose first two days are global probing either way), and the table is fitted from the first 3 and from all 7 days.

Reported per setting: minutes outside 216-252 V in daylight and at night (true voltages, any home), highest and lowest
voltage, correlation of the learned with the true table after 3 and 7 days, map accuracy, probing-week PV delivered,
and the PV the Volt-Watt itself removed (commanded output less delivered output).

Writes results/hd90/causal_probing_vw.json.  Usage: python hd90_causal_probing_vw.py --cases B1B --lag 1 --vw 1
"""
import argparse
import json
from pathlib import Path

import numpy as np

import learn_s2 as L2
import lite
from lite import ts, ex, M, feeder_groups, Network, RNG
from commission_week import CASES
from hd90_causal_probing import BASES, NB, K_INIT, K_MIN, K_MAX, DP_MIN, REG, feasible

HERE = Path(__file__).resolve().parent
VW1, VW2 = 251.5, 254.5


def solve_step(cfg, p1, q1, cmd, ph, kc, vw):
    """One time step: regulator (Package B) and local Volt-Watt settled together. Returns result, voltages, ratio,
    Volt-Watt fraction."""
    k = np.ones((1, 3))
    f = np.ones((1, 70))
    r = ts.run(cfg, p1, q1, cmd * f, k)
    for _ in range(3 if kc != 1.0 else 1):
        if kc != 1.0:
            k = lite.regulate_seen(ts.house_v(r, ph), np.ones((1, 70), bool), ph, k, REG, 1.0, "lower")
        if vw:
            f = ts.vw_settle(lambda rr, ff: ts.house_v(ts.run(cfg, p1[rr], q1[rr], cmd[rr] * ff, k[rr]), ph), f, VW1, VW2)
        r = ts.run(cfg, p1, q1, cmd * f, k)
    return r, ts.house_v(r, ph)[0], k[0], f[0]


def run_pass(cfg, p, q, pv, ph, heads, days, kc, seed, margin, noise_v, hist, lag, vw, noise_for_map):
    rng = np.random.default_rng(1000 + seed)
    T15 = 96 * days
    pp, qq, pa = p[:T15], q[:T15], pv[:T15]
    on = rng.random(pa.shape) >= 0.5                 # one pattern per 15-min interval, as learn_s2.py
    cmd_on = on.copy()
    rn = np.random.default_rng(3000 + seed)
    day15 = pa.max(axis=1) > 0
    L = 15 // lag                                    # decision steps per 15-min interval
    dt_h = lag / 60.0
    reg = kc != 1.0
    lvl = np.full(3, NB - 1)
    kv = np.full(3, K_INIT)
    prev = [None, None, None]
    past = []
    feeder_of = None
    keys = ("pv_actual_W", "node_voltage", "edge_current")
    snap = {x: [] for x in keys}
    v15, fr15 = np.zeros((T15, 70)), np.zeros((T15, 70))
    m = dict(ov_day=0.0, uv_day=0.0, ov_night=0.0, uv_night=0.0, vmax=-np.inf, vmin=np.inf, pv=0.0, vw_cut=0.0)
    for t in range(T15):
        if t == 96 * L2.ID_DAYS and feeder_of is None:          # map from the first two days (learn_s2.learned)
            d1 = _pack(snap, v15[:t], fr15[:t], cmd_on[:t], day15[:t], cfg, heads)
            vm1, om1, sm1 = L2.measure(d1["v"], d1["out"], d1["station"], noise_for_map, 0.0, seed)
            fo = L2.learn_map(vm1, om1, sm1, d1["bus"], d1["pair"], exclude=L2.not_following(om1, d1["off"])) // 3
            feeder_of = fo if np.bincount(fo, minlength=3).min() > 0 else None
            if feeder_of is not None:
                lvl[:] = lvl[0]; kv[:] = kv[0]; prev = [prev[0]] * 3
        late = feeder_of is not None
        groups = [np.flatnonzero(feeder_of == f) for f in range(3)] if late else [np.arange(70)]
        for s in range(L):
            share = np.zeros(70)
            for f, g in enumerate(groups):
                share[g] = BASES[lvl[f]]
            cmd = (pa[t] * share * on[t])[None]
            r, v, k, fvw = solve_step(cfg, pp[t:t + 1], qq[t:t + 1], cmd, ph, kc, vw)
            out = r["pv_actual_W"][0]
            ov, uv = v.max() > ts.VMAX + 1e-6, v.min() < ts.VMIN - 1e-6
            if day15[t]:
                m["ov_day"] += ov * lag; m["uv_day"] += uv * lag
                m["vmax"] = max(m["vmax"], v.max()); m["vmin"] = min(m["vmin"], v.min())
            else:
                m["ov_night"] += ov * lag; m["uv_night"] += uv * lag
            m["pv"] += out.sum() * dt_h / 1e6
            m["vw_cut"] += (cmd[0].sum() - out.sum()) * dt_h / 1e6
            if s == L - 1:                                       # the learning reading of this interval
                for x in keys:
                    snap[x].append(r[x])
                v15[t], fr15[t] = v, share
            # decision for the next step from this step's readings
            t_next = t + (s + 1) // L
            if t_next >= T15:
                break
            if not day15[t_next] or not day15[t]:
                lvl[:] = NB - 1 if not day15[t_next] else NB - 2
                prev = [None, None, None]
                past = []
                continue
            vm = v + (rn.normal(0.0, noise_v, 70) if noise_v > 0 else 0.0)
            om = out * (1 + rn.normal(0.0, 0.01, 70)) / 1e3
            u = vm / k[ph]
            s_now = np.array([BASES[lvl[f]] for f in range(len(groups))])
            P = np.array([om[g].sum() for g in groups])
            avail = np.where(s_now > 0, P / np.maximum(s_now, 1e-9), np.nan)
            for f, g in enumerate(groups):
                hi = u[g].max()
                if prev[f] is not None and abs(P[f] - prev[f][1]) >= DP_MIN:
                    kv[f] = float(np.clip(0.5 * kv[f] + 0.5 * np.clip((hi - prev[f][0]) / (P[f] - prev[f][1]), K_MIN, K_MAX), K_MIN, K_MAX))
                prev[f] = (hi, P[f])
            fo_ = np.zeros(70); ko = np.zeros(70)
            for f, g in enumerate(groups):
                fo_[g] = P[f]; ko[g] = kv[f]
            past = (past + [(u, fo_)])[-hist * L:]
            base = np.array([uu - ko * x for uu, x in past])
            u_hi = base.max(axis=0) + ko * fo_
            u_lo = base.min(axis=0) + ko * fo_

            def rise_for(levels):
                rise = np.zeros(70)
                for f2, g2 in enumerate(groups):
                    rise[g2] = kv[f2] * (avail[f2] * BASES[levels[f2]] - P[f2]) if s_now[f2] > 0 else 0.0
                return rise

            new = lvl.copy()
            for f in range(len(groups)):
                if s_now[f] == 0:
                    new[f] = NB - 2
                    continue
                new[f] = NB - 1
                for i in range(NB - 1):
                    trial = new.copy(); trial[f] = i
                    for f2 in range(f + 1, len(groups)):
                        trial[f2] = lvl[f2]
                    if feasible(u_hi, u_lo, rise_for(trial), ph, margin, reg):
                        new[f] = i
                        break
            for _ in range(NB):
                if feasible(u_hi, u_lo, rise_for(new), ph, margin, reg) or (new[:len(groups)] == NB - 1).all():
                    break
                new = np.minimum(new + 1, NB - 1)
            lvl[:len(groups)] = new[:len(groups)]
            if not late:
                lvl[:] = lvl[0]; kv[:] = kv[0]
    d = _pack(snap, v15, fr15, cmd_on, day15, cfg, heads)
    js = pa.max(axis=0) > 0
    m["mean_share_daylight"] = float(fr15[np.ix_(day15, js)].mean())
    m["pv_available"] = float((pa.sum(axis=1) * 0.25).sum() / 1e6)
    return d, m


def _pack(snap, v15, fr15, cmd_on, day, cfg, heads):
    r = {x: np.concatenate(snap[x]) for x in snap}
    T = len(v15)
    out = r["pv_actual_W"]
    c = Network(cfg)
    bus = r["node_voltage"][:, c.child[0], :]
    vb = bus[:, :3] - bus[:, 3:4]
    station = np.stack([np.real(vb * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1).reshape(T, 9)
    pair = day[:-1] & day[1:]
    return dict(v=np.where(day[:, None], v15, np.nan), out=out, station=station, bus=np.abs(vb), pair=pair,
                off=day[:, None] & ~cmd_on & (fr15 > 0))


def fit_days(d, days, noise_v, seed):
    n = 96 * days
    dd = {x: (y[:n] if x != "pair" else y[:n - 1]) for x, y in d.items()}
    vm, om, sm = L2.measure(dd["v"], dd["out"], dd["station"], noise_v, 0.0, seed)
    nf = L2.not_following(om, dd["off"])
    g = L2.learn_map(vm, om, sm, dd["bus"], dd["pair"], exclude=nf)
    return L2.fit(vm, om, sm, dd["bus"], dd["pair"], g, gls=True, struct=True), g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--margins", nargs="+", type=float, default=[1.0, 2.0])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.5, 1.2])
    ap.add_argument("--hist", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--lag", type=int, default=1, choices=[1, 15])
    ap.add_argument("--vw", type=int, default=1, choices=[0, 1])
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="adoption draw (lite.py)")
    ap.add_argument("--days", type=int, default=7, help="length of the pass; tables after 3, 7 and this many days")
    ap.add_argument("--out", default=str(HERE / "results" / "hd90" / "causal_probing_vw.json"))
    a = ap.parse_args()
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"note": __doc__.split("\n\n")[0], "rows": []}
    have = {(r["case"], r["margin_V"], r["noise_V"], r["hist"], r["lag_min"], r["vw"], r.get("adopt", 1.0), r.get("seed", 0), r.get("pass_days", 7)) for r in res["rows"]}
    for name in a.cases:
        net, ctrl, pf = CASES[name]
        ts.NETWORK = M / "Baselines" / "networks" / f"{net}.json"
        ex.STATE["tan"] = float(np.tan(np.arccos(pf))) if pf < 1 else 0.0
        cfg = ts.load_network(16.0); cfg["source_line_V"] = ex.V433
        p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, 16.0)
        ex.STATE["ph"] = ph
        _, heads, grp = feeder_groups(cfg, ph)
        if a.adopt < 1:
            has = np.zeros(70, bool)
            has[np.random.default_rng(a.seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
            pv = pv * has[None, :]
        kc = 0.93 if RNG[ctrl] else 1.0
        S0 = lite.sensitivity(cfg, p, q, pv, ph)
        js = pv.max(axis=0) > 0
        for margin in a.margins:
            for nv in a.noise:
                for hist in a.hist:
                    if (name, margin, nv, hist, a.lag, a.vw, a.adopt, a.seed, a.days) in have:
                        continue
                    d, m = run_pass(cfg, p, q, pv, ph, heads, a.days, kc, 0, margin, nv, hist, a.lag, bool(a.vw), nv)
                    row = {"case": name, "margin_V": margin, "noise_V": nv, "hist": hist, "lag_min": a.lag, "vw": a.vw, "adopt": a.adopt, "seed": a.seed, "pass_days": a.days,
                           "daylight_min_above_252": round(m["ov_day"], 1), "daylight_min_below_216": round(m["uv_day"], 1),
                           "night_min_above_252": round(m["ov_night"], 1), "night_min_below_216": round(m["uv_night"], 1),
                           "probing_vmax_V": round(float(m["vmax"]), 2), "probing_vmin_V": round(float(m["vmin"]), 2),
                           "pv_available_MWh": round(m["pv_available"], 3), "probing_pv_delivered_MWh": round(m["pv"], 3),
                           "vw_removed_MWh": round(m["vw_cut"], 3), "mean_share_daylight": round(m["mean_share_daylight"], 3)}
                    for days in sorted({3, 7, a.days}):
                        S, g = fit_days(d, days, nv, 0)
                        row[f"corr_{days}d"] = round(float(np.corrcoef(S[:, js].ravel(), S0[:, js].ravel())[0, 1]), 4)
                        row[f"map_accuracy_{days}d"] = round(float((g == grp).mean()), 3)
                    res["rows"].append(row)
                    print(json.dumps(row), flush=True)
                    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
