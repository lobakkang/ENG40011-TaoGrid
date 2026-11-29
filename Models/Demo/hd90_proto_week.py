"""The T73 commissioning week acted out on the prototype's twin, minute by minute (report request, 28 November 2026).

hd90_proto_b1.py learned its table with the offline study pass (Design_433V/hd90_causal_probing_vw.py) and ran only
the probing day and the learned day on the twin. Here the whole commissioning week runs on the twin: B1 Package B (--net B2: the strong network),
16 kWp on half the homes (seed 1; --every 1: every home), days 1-7 of 2025 (--days 14: days 1-14), 06:00-19:00 each day, one simulated minute at a time, with the
prototype's causal probing controller (hd90_proto_b1.CausalProbe: readings of the previous minute, learned rise per kW,
regulator rule of probe.py, heads and transformer at or below 98 %), the design's static inverter Volt-Watt
251.5-254.5 V, and reading noise. A new twin is built for each day (its loads and PV interpolated to one minute); the
controller's state (learned rise per kW) and the regulator ratio are carried from day to day. Days 1-2 probe the whole network as one group
(every feeder head checked against the whole change); the feeder-phase map learned from them sets the per-feeder
probing from day 3, as learn_s2.py. The table and the map are fitted from the twin's own readings, one per 15-minute
slot (the last minute of each slot: home voltages, inverter outputs, station feeder-phase powers and bus voltage),
with learn_s2.measure / learn_map / not_following / fit unchanged, after 3 and 7 days.
The probing commands are sent to the inverters directly, as in the recorded demonstration (probe.py): safety.py's
export-limit rules would hold the on/off probing steps back, so they are not applied during commissioning.
--safe 1: the probing commands pass safety.py, heads and transformer at or below 90 % while probing, and the learned
controller's section estimate from day 3 (hd90_proto_b1.py). --start D: the week begins on day D of 2025 (-1: the
sunniest run of consecutive days). Over-rating is also judged on 10-minute means of each conductor (windows10,
ol10_windows), as T59 does. --save writes the learned tables and maps.
Remedies (--prereg 1, --ramp R) as described in hd90_proto_b1.py. Minutes over a rating count any conductor
(mid-feeder sections included) and the transformer; minutes below 204 V are counted too (IEC 61727 inverter trip,
not modelled by the twin).
Then the learned control (l2.L2Adaptive through safety.py) runs on the clearest and on the most variable day with the
7-day table, as hd90_proto_b1.py.

Usage: python hd90_proto_week.py --hist 1 --noise 0.5 --margin 1 --out x.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import hd90_proto_b1 as P
import l2 as l2mod
import safety as safemod
import learn_s2 as L2
import lite
from sparse import feeder_groups

START, END = 6 * 60, 19 * 60


def learned_day(day, S, g, uneven=True, noise_seed=0, net="B1"):
    tw = P.TwinVW(16.0, net, uneven=uneven, seed=1, day=day)
    rng = np.random.default_rng(noise_seed)
    tw.reset(P.START); tw.vw_cut_w = 0.0
    safe = safemod.Safety(tw.rating_w)
    ctl = l2mod.L2Adaptive(tw, S, grp=g)
    tw.step()
    sc, dts = P.score(), []
    for i in range(5 + P.END - P.START):
        last = tw.step()
        meas = tw.measurements(rng)
        c0 = time.perf_counter()
        cmd = ctl.update(meas, last["vbus"], last["S"], tw.k, last["edge_loading"])
        k, caps = safe.check(last["t"], cmd, tw.k, ctl.caps, 0.0, int(((last["v"] > 252) | (last["v"] < 216)).sum()))
        dts.append(time.perf_counter() - c0)
        tw.k = k; ctl.caps = caps; tw.cap = safe.field_caps(last["t"], ctl.caps)
        if i == 4:
            kk, cp, lo = tw.k.copy(), tw.cap.copy(), tw.local.copy()
            tw.reset(P.START); tw.k, tw.cap, tw.local = kk, cp, lo; tw.vw_cut_w = 0.0
            tw.step()
            continue
        if i > 4:
            P.add(sc, tw, last)
    out = {k: round(v, 2) if isinstance(v, float) else v for k, v in sc.items()}
    out.update({"date": tw.date, "l2_ms_mean": round(1e3 * float(np.mean(dts)), 2), "l2_ms_max": round(1e3 * float(np.max(dts)), 2)})
    return out


def fit(snap, n, noise):
    v, out, st, bus, day, dayno, off = (snap[k][:n] for k in ("v", "out", "station", "bus", "day", "dayno", "off"))
    pair = day[:-1] & day[1:] & (dayno[:-1] == dayno[1:])
    vm, om, sm = L2.measure(np.where(day[:, None], v, np.nan), out, st, noise, 0.0, 0)
    nf = L2.not_following(om, off)
    g = L2.learn_map(vm, om, sm, bus, pair, exclude=nf)
    return L2.fit(vm, om, sm, bus, pair, g, gls=True, struct=True), g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--net", default="B1", choices=["B1", "B2"])
    ap.add_argument("--safe", type=int, default=0, help="1: probe through safety.py, heads/transformer at 90 %, section estimate from day 3")
    ap.add_argument("--start", type=int, default=0, help="first day of the week (0 = 1 January); -1: the 14 sunniest consecutive days")
    ap.add_argument("--save", default="", help="write the learned tables and maps (3, 7, days) to this .npz")
    ap.add_argument("--every", type=int, default=0, help="1: PV on every home instead of half")
    ap.add_argument("--prereg", type=int, default=0, help="1: regulator one step up before each pattern switch (remedy a)")
    ap.add_argument("--ramp", type=int, default=0, help="R > 0: inverters ramp over R minutes at pattern switches (remedy b)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    UNEVEN = not a.every
    tw0 = P.TwinVW(16.0, a.net, uneven=UNEVEN, seed=1, day=0)
    p, q, pv, ph = tw0.year
    lite.ex.STATE["tan"] = 0.0; lite.ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(tw0.cfg, ph)
    S0 = lite.sensitivity(tw0.cfg, p, q, pv, ph)
    js = pv.max(axis=0) > 0
    if a.start < 0:                                           # the sunniest run of a.days consecutive days of the year
        e = pv[:, tw0.has].sum(axis=1).reshape(-1, 96).sum(axis=1)
        a.start = int(np.argmax(np.convolve(e, np.ones(a.days), "valid")))
    rng = np.random.default_rng(0)
    snap = {k: [] for k in ("v", "out", "station", "bus", "day", "dayno", "off")}
    sc = P.score()
    sc.update({"min_above_252": 0, "min_below_216": 0, "min_below_204": 0, "windows10": 0, "ol10_windows": 0, "ol10_max_loading": 0.0})
    feeder_of, pr = None, None
    per_day = []
    for d in range(a.days):
        if d == 2:                                            # the map from the first two days
            n2 = len(snap["v"])
            S2, g2 = fit({k: np.array(x) for k, x in snap.items()}, n2, a.noise)
            feeder_of = g2 // 3 if np.bincount(g2 // 3, minlength=3).min() > 0 else None
        tw = P.TwinVW(16.0, a.net, uneven=UNEVEN, seed=1, day=a.start + d)
        fo = feeder_of if feeder_of is not None else np.zeros(70, int)
        kv_prev = None if pr is None else pr.kv.copy()
        pr = P.CausalProbe(tw, fo, a.margin, a.hist, a.noise, rng)
        pr.prereg, pr.ramp = bool(a.prereg), a.ramp
        if a.safe:
            pr.cap = 0.90
            if d >= 2 and feeder_of is not None:
                pr.set_sections(S2, g2)
            safe = safemod.Safety(tw.rating_w)
        el_day = []
        if kv_prev is not None:
            pr.kv[:] = kv_prev.max() if (d == 2 and feeder_of is not None) else kv_prev
        tw.reset(START); tw.vw_cut_w = 0.0
        if d > 0:
            tw.k = k_end.copy()                               # the regulator keeps its ratio overnight
        last, dsc = None, P.score()
        while tw.t < END:
            if a.safe:
                k_cmd, caps_cmd = pr.command(last, tw.k)
                viol = 0 if last is None else int(((last["v"] > 252) | (last["v"] < 216)).sum())
                k_ok, caps_ok = safe.check(tw.t, {"k": k_cmd, "caps": caps_cmd}, tw.k, tw.cap, 0.0, viol)
                tw.k, tw.cap = k_ok, safe.field_caps(tw.t, caps_ok)
            else:
                tw.k, tw.cap = pr.command(last, tw.k)
            share = pr.base[fo] if hasattr(pr, "base") and np.ndim(pr.base) else np.zeros(70)
            cmd_on = pr.on & tw.has
            last = tw.step()
            P.add(dsc, tw, last)
            el_day.append(np.r_[last["edge_loading"].max(axis=1), last["tx"]])
            v = last["v"]
            sc["min_above_252"] += int((v > 252.0).any()); sc["min_below_216"] += int((v < 216.0).any()); sc["min_below_204"] += int((v < 204.0).any())
            if (last["t"] + 1) % 15 == 0:
                snap["v"].append(v.copy()); snap["out"].append(last["pv_out"].copy())
                snap["station"].append(np.real(last["S"]).reshape(9)); snap["bus"].append(last["vbus"].copy())
                isday = bool(last["pv_av"].sum() > 0)
                snap["day"].append(isday); snap["dayno"].append(d)
                snap["off"].append(isday & ~cmd_on & (share > 0))
        k_end = tw.k.copy()
        el = np.array(el_day)                                 # (minutes, conductors + transformer), worst phase
        nb = len(el) // 10
        m10 = el[:nb * 10].reshape(nb, 10, -1).mean(axis=1)
        sc["windows10"] += nb
        sc["ol10_windows"] += int((m10 > 1.0).any(axis=1).sum())
        sc["ol10_max_loading"] = max(sc["ol10_max_loading"], float(m10.max()) if nb else 0.0)
        per_day.append({"day": d + 1, "date": tw.date, **{k: round(x, 2) if isinstance(x, float) else x for k, x in dsc.items()}})
        for k in ("minutes", "out_min", "ol_min", "ol_transformer_min", "ol_head_min", "ol_section_min"):
            sc[k] += dsc[k]
        sc["ol_max_loading"] = max(sc["ol_max_loading"], dsc["ol_max_loading"])
        for k in ("kWh", "kWh_av", "vw_removed_kWh"):
            sc[k] += dsc[k]
        sc["vmax"] = max(sc["vmax"], dsc["vmax"]); sc["vmin"] = min(sc["vmin"], dsc["vmin"])
        print(json.dumps(per_day[-1]), flush=True)
    S_all = {k: np.array(x) for k, x in snap.items()}
    out = {"safe": a.safe, "start_day": a.start, "start_date": per_day[0]["date"] if per_day else None, "net": a.net, "package": "B", "kw": 16.0, "adopt": 0.5 if UNEVEN else 1.0, "seed": 1 if UNEVEN else 0, "hist": a.hist, "noise_V": a.noise, "margin_V": a.margin, "prereg": a.prereg, "ramp_min": a.ramp,
           "week": {k: round(x, 2) if isinstance(x, float) else x for k, x in sc.items()}, "per_day": per_day,
           "map_from_first_two_days_feeder_accuracy": None if feeder_of is None else round(float((feeder_of == grp // 3).mean()), 3)}
    tables = {}
    for days in sorted({3, 7, a.days} & set(range(1, a.days + 1))):
        n = int(np.searchsorted(S_all["dayno"], days, side="left")) if days < a.days else len(S_all["dayno"])
        S, g = fit(S_all, n, a.noise)
        tables[days] = (S, g)
        out[f"corr_{days}d"] = round(float(np.corrcoef(S[:, js].ravel(), S0[:, js].ravel())[0, 1]), 4)
        out[f"map_accuracy_{days}d"] = round(float((g == grp).mean()), 3)
    if a.save:
        np.savez(a.save, **{f"S{dd}": tables[dd][0] for dd in tables}, **{f"g{dd}": tables[dd][1] for dd in tables})
        out["tables_file"] = a.save
    S, g = tables[a.days]
    pvd = pv[:, tw0.has].sum(axis=1).reshape(-1, 96)
    e = pvd.sum(axis=1)
    clear = int(np.argmax(e))
    variable = int(np.argmax(np.abs(np.diff(pvd, axis=1)).sum(axis=1) / np.maximum(2 * pvd.max(axis=1), 1.0) * (e > 0.3 * e.max())))
    out["learned_clear_day"] = learned_day(clear, S, g, UNEVEN, net=a.net)
    out["learned_variable_day"] = learned_day(variable, S, g, UNEVEN, net=a.net)
    out["runtime_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
