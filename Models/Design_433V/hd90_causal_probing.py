"""Causal probing for self-commissioning version 2 (report request, 28 November 2026).

learn_s2.probe_data chooses each interval's probing share from that interval's own voltages under every share (it solves
the network at every share and keeps the largest one in band), which a real controller cannot do. Here the share of
interval t is chosen only from what the controller has read at interval t-1, at the share it actually applied: the
reported voltage of every home (with the reading noise), the inverter outputs and its own regulator ratio. It predicts
the next interval and takes the largest share (per feeder after the first ID_DAYS days, the whole network before) for
which every predicted home voltage stays inside 216 + m to 252 - m volts, m the margin:
  normalised reading     u_i = reading_i / ratio of its phase (the voltage the home would have at ratio 1)
  feeder output          P_f = sum of the reported inverter outputs of the feeder (1 % reading error), and P_f / s
                         the output at share 1 with the same on/off pattern (persistence: the sun of t-1)
  predicted              u_i + k_f x (P_f / s x share - P_f), k_f the rise of the feeder's highest normalised reading per
                         kW of feeder output, learned online
  Package B (regulator)  feasible when on every phase a ratio within +/-10 % puts the highest predicted home at or below
                         252 - m and the lowest at or above 216 + m (the regulator then sets it, as in normal operation)
  Package A              feasible when the highest predicted home is at or below 252 - m
k_f starts at 0.5 V/kW and is updated after every interval whose feeder output changed by at least 5 kW, from the
change of the highest normalised reading (half old, half new, kept within 0.02-2 V/kW). From a share of 0 (each
morning) only the smallest share (0.05) is allowed, as P_f / s is not known yet. With per-feeder shares the
combination is checked on every home and lowered one level on every feeder until it passes. A share of 0 is always
allowed.
Load window (--hist N): the readings less the learned PV part (k_f x P_f) of the last N daylight intervals of the day;
the upper check uses the highest of them and the lower check the lowest, at the feeder output of t-1. N = 1 is the rule
as asked (the previous interval only), N = 4 and 8 look back one and two hours, against the household load swings
that one interval does not show. Shares: learn_s2 BASES_10 (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0). Each interval is solved on its
own (the steps are independent apart from this rule), so the result is exact. The regulator of Package B keeps working
during commissioning as in learn_s2.py. Everything else is learn_s2.py unchanged: random on/off pattern (seed), map
from the first two days, generalised least squares fit with the structure, per-feeder probing after two days,
inverters that do not follow found from commands and readings.

Cases as commission_week.py: B1 Package B, B2 Package A, B2 Package B, 2025, 16 kWp on every home, nominal 11 kV.
Writes results/hd90/causal_probing.json.  Usage: python hd90_causal_probing.py [--margins 1 2] [--noise 0.5 1.2]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import learn_s2 as L2
import lite
from lite import ts, ex, M, feeder_groups, Network, RNG
from commission_week import CASES

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "hd90"
BASES = np.array(L2.BASES_10)
NB = len(BASES)
K_INIT, K_MIN, K_MAX = 0.5, 0.02, 2.0        # V per kW of feeder output
DP_MIN = 5.0                                  # kW change needed to update the estimate
REG = 0.10


def _run_k(cfg, pp, qq, pa, ph, kc):
    """learn_s2._run, also returning the regulator ratios it applied."""
    k = np.ones((len(pp), 3))
    r = ts.run(cfg, pp, qq, pa, k)
    if kc != 1.0:
        seen = np.ones(pa.shape, bool)
        for _ in range(3):
            k = lite.regulate_seen(ts.house_v(r, ph), seen, ph, k, REG, 1.0, "lower")
            r = ts.run(cfg, pp, qq, pa, k)
    return r, ts.house_v(r, ph), k


def feasible(u_hi, u_lo, rise, ph, margin, reg):
    """u_hi, u_lo: normalised readings (70) for the upper and the lower check, rise: predicted rise per home (70)."""
    hi_l, lo_l = ts.VMAX - margin, ts.VMIN + margin
    pred = u_hi + rise
    if not reg:
        return pred.max() <= hi_l
    lo_pred = u_lo + np.minimum(rise, 0.0)
    for a in range(3):
        m = ph == a
        if not m.any():
            continue
        lo_k = max(lo_l / lo_pred[m].min(), 1 - REG)
        hi_k = min(hi_l / pred[m].max(), 1 + REG)
        if lo_k > hi_k:
            return False
    return True


def causal_probe(cfg, p, q, pv, ph, heads, days, kc, seed, feeder_of, margin, noise_v, hist=1):
    """As learn_s2.probe_data (variant all) with the causal share rule. Returns the arrays learn_s2.learned needs, plus
    the true voltages of every step and the applied share of every home."""
    rng = np.random.default_rng(1000 + seed)
    sl = slice(0, 96 * days)
    pp, qq, pa = p[sl], q[sl], pv[sl]
    T = len(pp)
    on = rng.random(pa.shape) >= 0.5
    cmd_on = on.copy()
    rn = np.random.default_rng(3000 + seed)
    day = pa.max(axis=1) > 0
    reg = kc != 1.0
    late_groups = [np.flatnonzero(feeder_of == f) for f in range(3)] if feeder_of is not None else None
    lvl = np.full(3, NB - 1)
    kv = np.full(3, K_INIT)
    prev = [None, None, None]                       # (highest normalised reading, share) of the last interval, per feeder
    past = []                                       # (u, feeder output of each home's feeder) of this day's intervals
    fr = np.zeros((T, 70))
    v_all = np.zeros((T, 70))
    keys = ("pv_actual_W", "node_voltage", "edge_current")
    rec = {x: [] for x in keys}
    for t in range(T):
        late = late_groups is not None and t >= 96 * L2.ID_DAYS
        groups = late_groups if late else [np.arange(70)]
        share = np.zeros(70)
        for f, g in enumerate(groups):
            share[g] = BASES[lvl[f]]
        fr[t] = share
        r, v, k = _run_k(cfg, pp[t:t + 1], qq[t:t + 1], (pa[t] * share * on[t])[None], ph, kc)
        v_all[t] = v[0]
        for x in keys:
            rec[x].append(r[x])
        if t + 1 >= T:
            break
        if not day[t + 1] or not day[t]:            # night, or the first daylight interval: start from 0
            lvl[:] = NB - 1 if not day[t + 1] else NB - 2
            prev = [None, None, None]
            past = []
            continue
        vm = v[0] + (rn.normal(0.0, noise_v, 70) if noise_v > 0 else 0.0)
        om = r["pv_actual_W"][0] * (1 + rn.normal(0.0, 0.01, 70)) / 1e3        # reported inverter outputs, kW
        u = vm / k[0][ph]
        s_now = np.array([BASES[lvl[f]] for f in range(len(groups))])
        P = np.array([om[g].sum() for g in groups])
        avail = np.where(s_now > 0, P / np.maximum(s_now, 1e-9), np.nan)       # feeder output at share 1, same pattern
        for f, g in enumerate(groups):              # learn the rise of the highest home per kW of feeder output
            hi = u[g].max()
            if prev[f] is not None and abs(P[f] - prev[f][1]) >= DP_MIN:
                k_obs = np.clip((hi - prev[f][0]) / (P[f] - prev[f][1]), K_MIN, K_MAX)
                kv[f] = float(np.clip(0.5 * kv[f] + 0.5 * k_obs, K_MIN, K_MAX))
            prev[f] = (hi, P[f])
        fo = np.zeros(70); ko = np.zeros(70)
        for f, g in enumerate(groups):
            fo[g] = P[f]; ko[g] = kv[f]
        past = (past + [(u, fo)])[-hist:]
        base = np.array([uu - ko * pp_ for uu, pp_ in past])      # readings less the learned PV part, last `hist` intervals
        u_hi = base.max(axis=0) + ko * fo                          # worst load state of the window at today's output
        u_lo = base.min(axis=0) + ko * fo

        def rise_for(levels):
            rise = np.zeros(70)
            for f2, g2 in enumerate(groups):
                rise[g2] = kv[f2] * (avail[f2] * BASES[levels[f2]] - P[f2]) if s_now[f2] > 0 else 0.0
            return rise

        new = lvl.copy()
        for f in range(len(groups)):                # largest share predicted to stay inside the band
            if s_now[f] == 0:                       # output at share 1 not known yet: smallest step only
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
        for _ in range(NB):                         # the combination on every home
            if feasible(u_hi, u_lo, rise_for(new), ph, margin, reg) or (new[:len(groups)] == NB - 1).all():
                break
            new = np.minimum(new + 1, NB - 1)
        lvl[:len(groups)] = new[:len(groups)]
        if not late:
            lvl[:] = lvl[0]
            kv[:] = kv[0]
    r = {x: np.concatenate(rec[x]) for x in keys}
    out = r["pv_actual_W"]
    c = Network(cfg)
    bus = r["node_voltage"][:, c.child[0], :]
    vb = bus[:, :3] - bus[:, 3:4]
    station = np.stack([np.real(vb * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1).reshape(T, 9)
    pair = day[:-1] & day[1:]
    v_day = np.where(day[:, None], v_all, np.nan)
    off = day[:, None] & ~cmd_on & (fr > 0)
    return dict(v=v_day, out=out, station=station, bus=np.abs(vb), pair=pair, off=off, v_true=v_all, share=fr, day=day)


def learned_causal(cfg, p, q, pv, ph, grp_model, heads, days, noise_v, kc, seed, margin, hist=1):
    """learn_s2.learned (variant all) with causal_probe in place of probe_data."""
    d1 = causal_probe(cfg, p, q, pv, ph, heads, L2.ID_DAYS, kc, seed, None, margin, noise_v, hist)
    vm1, om1, sm1 = L2.measure(d1["v"], d1["out"], d1["station"], noise_v, 0.0, seed)
    feeder_of = L2.learn_map(vm1, om1, sm1, d1["bus"], d1["pair"], exclude=L2.not_following(om1, d1["off"])) // 3
    if np.bincount(feeder_of, minlength=3).min() == 0:
        feeder_of = None
    d = causal_probe(cfg, p, q, pv, ph, heads, days, kc, seed, feeder_of, margin, noise_v, hist)
    vm, om, sm = L2.measure(d["v"], d["out"], d["station"], noise_v, 0.0, seed)
    nf = L2.not_following(om, d["off"])
    g = L2.learn_map(vm, om, sm, d["bus"], d["pair"], exclude=nf)
    S = L2.fit(vm, om, sm, d["bus"], d["pair"], g, gls=True, struct=True)
    return S, g, d


def week_metrics(d, pv, dur, days):
    sl = slice(0, 96 * days)
    h = dur[sl]
    v, day = d["v_true"], d["day"]
    ov = (v > ts.VMAX + 1e-6).any(axis=1)
    uv = (v < ts.VMIN - 1e-6).any(axis=1)
    js = pv[sl].max(axis=0) > 0
    return {"pv_available_MWh": round(float((pv[sl] * h[:, None]).sum() / 1e6), 3),
            "probing_pv_delivered_MWh": round(float((d["out"] * h[:, None]).sum() / 1e6), 3),
            "daylight_min_above_252": round(float((ov & day) @ h) * 60, 1),
            "daylight_min_below_216": round(float((uv & day) @ h) * 60, 1),
            "night_min_below_216": round(float((uv & ~day) @ h) * 60, 1),
            "night_min_above_252": round(float((ov & ~day) @ h) * 60, 1),
            "probing_vmax_V": round(float(v[day].max()), 2), "probing_vmin_V": round(float(v[day].min()), 2),
            "mean_share_daylight": round(float(d["share"][np.ix_(day, js)].mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margins", nargs="+", type=float, default=[1.0, 2.0])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.5, 1.2])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--days", nargs="+", type=int, default=[3, 7])
    ap.add_argument("--hist", nargs="+", type=int, default=[1, 4, 8])
    ap.add_argument("--out", default=str(OUT / "causal_probing.json"))
    a = ap.parse_args()
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"note": __doc__.split("\n\n")[0].replace("\n", " "), "rows": []}
    have = {(r["case"], r["margin_V"], r["noise_V"], r["days"], r["hist"]) for r in res["rows"]}
    for name in a.cases:
        net, ctrl, pf = CASES[name]
        ts.NETWORK = M / "Baselines" / "networks" / f"{net}.json"
        ex.STATE["tan"] = float(np.tan(np.arccos(pf))) if pf < 1 else 0.0
        cfg = ts.load_network(16.0); cfg["source_line_V"] = ex.V433
        p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, 16.0)
        ex.STATE["ph"] = ph
        _, heads, grp = feeder_groups(cfg, ph)
        kc = 0.93 if RNG[ctrl] else 1.0
        S0 = lite.sensitivity(cfg, p, q, pv, ph)
        js = pv.max(axis=0) > 0
        for margin in a.margins:
            for nv in a.noise:
                for days in a.days:
                  for hist in a.hist:
                    if (name, margin, nv, days, hist) in have:
                        continue
                    S, g, d = learned_causal(cfg, p, q, pv, ph, grp, heads, days, nv, kc, 0, margin, hist)
                    row = {"case": name, "margin_V": margin, "noise_V": nv, "days": days, "hist": hist,
                           "corr": round(float(np.corrcoef(S[:, js].ravel(), S0[:, js].ravel())[0, 1]), 4),
                           "map_accuracy": round(float((g == grp).mean()), 3), **week_metrics(d, pv, dur, days)}
                    res["rows"].append(row)
                    print(json.dumps(row), flush=True)
                    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
