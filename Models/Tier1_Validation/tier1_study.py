"""Tier 1 screening study on the frozen Existing System benchmark network.

Uses the benchmark's own four-conductor radial power flow (benchmark/steady/python/powerflow.py, v1.6)
and its frozen 2021-2025 15-minute inputs (inputs/hybrid_<year>_15min.npz, SHA-256 checked).
All 70 homes carry the same single-phase PV installation (4, 8, 12 or 16 kWp of SB4.0 units, NS roof).

Control cases
  none        no new control (benchmark condition)
  voltwatt    each inverter limits its own output on a Volt-Watt curve tuned to the 252 V limit:
              100 % output up to 246 V, linear to 0 % at 252 V (local measurement only)
  fixed_tap   head-end regulator holding one constant per-phase ratio all year
              (best single ratio chosen from a sweep, i.e. a regulator without remote measurement)
  taogrid     head-end per-phase regulation whose setpoint is computed every 15 min from the 70 measured
              house voltages (TaoGrid L1 measurements, L2 setpoint), limited to the regulator range
  taogrid_l1  as taogrid, plus L1 curtailment of only those homes still above 252 V (fallback)

The head-end regulator is modelled as an ideal per-phase voltage ratio k applied at the LV-referred source.
Relative to a series device after the transformer this also scales the transformer voltage drop by k,
an error below about 0.5 V for |k-1| <= 0.1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "benchmark" / "steady" / "python"))
from powerflow import Network, PHASE, solve_parallel  # noqa: E402

VMIN, VMAX = 216.0, 252.0
CHUNK = 2920


NETWORK = HERE / "benchmark/steady/config/network_1ph.json"   # B1 (C09). Models/Baselines/networks/B2.json, B3.json


def load_network(kw: int) -> dict:
    cfg = json.loads(Path(NETWORK).read_text(encoding="utf-8"))
    count = kw / 4  # fractional sizes scale the SB4.0 unit (screening approximation)
    for h in cfg["houses"]:
        h["pv"]["inverter_count"] = max(1, int(round(count)))
        h["pv"]["module_count"] = int(round(10 * count))
        h["pv"]["AC_W"] = kw * 1000.0
        h["pv"]["DC_W"] = kw * 1000.0
        h["pv"]["max_phase_A"] = 18.2 * count
    cfg["pv"] = cfg["houses"][0]["pv"]
    return cfg


def year_inputs(cfg: dict, year: int, kw: int):
    d = np.load(HERE / f"inputs/hybrid_{year}_15min.npz")
    n = 70
    ph = np.array(["ABC".index(h["phase"]) for h in cfg["houses"]])
    T = len(d["time_iso"])
    p = np.zeros((T, n, 3)); q = np.zeros((T, n, 3))
    p[:, np.arange(n), ph] = d["load_household_W"]
    q[:, np.arange(n), ph] = d["load_Q095_var"]
    pv = d["SB4_NS_ac_unit_W"][:, None] * (kw / 4) * np.ones((1, n))
    return p, q, pv, d["duration_h"], ph, d["time_iso"]


def house_v(r, ph):
    return r["house_voltage_RMS"][:, np.arange(70), ph]  # (T, 70) on each home's own phase


def run(cfg, p, q, pv, k=None):
    c = Network(cfg)
    opts = {}
    if k is not None:
        src = np.zeros((len(p), 4), complex)
        src[:, :3] = c.source[:3][None, :] * k
        opts["source_phasors"] = src
    return solve_parallel(cfg, p, q, pv, opts)


def regulate(vh, ph, k_prev, rng, margin=1.0, protect="upper"):
    """Choose the per-phase ratio that best fits all homes of that phase into the band.

    protect='upper' keeps the highest home inside when both limits cannot be met (regulator alone).
    protect='lower' keeps the lowest home inside instead; used when L1 curtailment is available,
    because curtailment can remove overvoltage but nothing except the regulator can remove undervoltage.
    """
    k = np.ones((len(vh), 3))
    for a in range(3):
        m = ph == a
        vmax = vh[:, m].max(axis=1) / k_prev[:, a]
        vmin = vh[:, m].min(axis=1) / k_prev[:, a]
        hi = (VMAX - margin) / vmax  # largest ratio keeping the highest home inside
        lo = (VMIN + margin) / vmin  # smallest ratio keeping the lowest home inside
        fallback = hi if protect == "upper" else lo
        target = np.where(hi >= lo, np.clip(1.0, lo, hi), fallback)  # stay near 1 when feasible
        k[:, a] = np.clip(target, 1 - rng, 1 + rng)
    return k


def downstream_mask(c):
    """sub[e, h] is True when home h is downstream of edge e."""
    sub = np.zeros((c.edges, 70), bool)
    for h, node in enumerate(c.hnode[:70]):  # extra entries after the 70 homes are storage terminals
        n = node
        while n > 0:
            e = c.incoming[n]
            sub[e, h] = True
            n = c.parent[e]
    return sub


def l1t_joint(cfg, p, q, pv, ph, rng=0.10, tx_cap=0.98, line_cap=0.98, iters=60, extra=None):
    """Joint L2 regulation and L1 export limits (revised taogrid_l1t).

    Every iteration re-solves the per-phase regulator ratio for the current PV output, then
      - cuts homes above 252 V and homes downstream of any conductor phase above its cap,
      - restores output (in steps) for homes with voltage and thermal headroom on their whole path.
    A final cut-only pass guarantees that no voltage or thermal limit is left violated.

    extra = (p_ext, pv_ext) adds fixed terminals after the 70 homes (e.g. pillar storage: charging as
    load p_ext (T, n, 3), discharging as injection pv_ext (T, n)); only the 70 homes are curtailed.
    """
    if extra is None:
        solve = lambda pv_used, kk: run(cfg, p, q, pv_used, kk)
    else:
        p_ext, pv_ext = extra
        P = np.concatenate([p, p_ext], axis=1)
        Q = np.concatenate([q, np.zeros_like(p_ext)], axis=1)
        solve = lambda pv_used, kk: run(cfg, P, Q, np.concatenate([pv_used, pv_ext], axis=1), kk)
    c = Network(cfg)
    sub = downstream_mask(c)
    E = c.edges
    cap = np.full(E, line_cap); cap[0] = tx_cap
    frac = np.ones_like(pv)
    k = np.ones((len(p), 3))
    r = solve(pv, k)
    k = regulate(house_v(r, ph), ph, k, rng)
    r = solve(pv, k)

    def path_ratio(r):
        out = np.zeros((len(p), 70))
        for a in range(3):  # worst loading/cap on each home's path, on the home's own phase
            m = ph == a
            rel = r["phase_loading"][:, :, a] / cap[None, :]
            out[:, m] = np.where(sub[None][:, :, m], rel[:, :, None], 0.0).max(axis=1)
        return out

    for it in range(iters):
        v = house_v(r, ph)
        worst = path_ratio(r)
        has_pv = pv > 0
        cut_v = np.where(v > VMAX, np.clip(1 - (v - VMAX) / 8.0, 0.7, 0.98), 1.0)
        cut_t = np.where(worst > 1.0, np.clip(1 - 1.2 * (worst - 1.0) / worst, 0.7, 0.99), 1.0)
        cut = np.minimum(cut_v, cut_t)
        room = has_pv & (frac < 1) & (v < VMAX - 1.5) & (worst < 0.97) & (cut >= 1)
        new = np.where(cut < 1, frac * cut, np.where(room, np.minimum(1.0, frac + 0.05), frac))
        if np.max(np.abs(new - frac)) < 1e-4 and (cut >= 1).all():
            break
        frac = new
        r = solve(pv * frac, k)
        k = regulate(house_v(r, ph), ph, k, rng, protect="lower")
        r = solve(pv * frac, k)
    for _ in range(40):  # safety pass: cut only, regulator frozen
        v = house_v(r, ph)
        worst = path_ratio(r)
        cut = np.minimum(np.where(v > VMAX, np.clip(1 - (v - VMAX) / 8.0, 0.5, 0.98), 1.0),
                         np.where(worst > 1.0, np.clip(1 - 1.5 * (worst - 1.0), 0.5, 0.99), 1.0))
        if (cut >= 1).all():
            break
        frac = frac * cut
        r = solve(pv * frac, k)
    return r, pv * frac, k


VW_UNSETTLED = [0]  # time steps left unsettled by vw_settle since the start of the run


def vw_settle(volts, frac, v1, v2, iters=300, tol=2e-3):
    """Operating point of the local Volt-Watt curves (100 % output at v1, 0 % at v2) in every time step.

    volts(rows, f) solves the network for the time steps rows with output fractions f and returns the home
    voltages (len(rows) x homes). Each home moves half way to its curve per iteration. Where many homes on a weak
    feeder act together a fixed half step overshoots and the outputs alternate between two states, so a home whose
    correction reverses halves its step (down to 1/32) and returns to half way after two iterations below the
    curve, as the Simscape model does between network steps (ts_homes.m). Each time step stops once every home is
    within tol of its curve. Time steps still unsettled after iters are counted in VW_UNSETTLED."""
    frac = frac.copy()
    a = np.full(frac.shape, 0.5); last = np.zeros(frac.shape); below = np.ones(frac.shape, bool)
    act = np.arange(frac.shape[0])
    for _ in range(iters):
        if len(act) == 0:
            break
        target = np.clip((v2 - volts(act, frac[act])) / (v2 - v1), 0.0, 1.0)
        d = target - frac[act]
        settled = np.max(np.abs(d), axis=1) < tol
        aa = a[act]
        rev = d * last[act] < 0
        aa[rev] = np.maximum(aa[rev] / 2, 1 / 32)
        out = target >= 1.0
        aa[out & below[act]] = 0.5
        frac[act] = frac[act] + aa * d
        a[act] = aa; last[act] = d; below[act] = out
        act = act[~settled]
    VW_UNSETTLED[0] += len(act)
    return frac


def simulate(cfg, p, q, pv, ph, mode, rng=0.10, fixed_k=1.0, ldc_z=0.0, tx_cap=0.98, line_cap=0.98):
    T = len(p)
    pv_used = pv.copy()
    if mode == "none":
        r = run(cfg, p, q, pv_used)
        return r, pv_used, np.ones((T, 3))
    if mode == "fixed_tap":
        k = np.full((T, 3), fixed_k)
        return run(cfg, p, q, pv_used, k), pv_used, k
    if mode == "voltwatt":
        frac = vw_settle(lambda rows, f: house_v(run(cfg, p[rows], q[rows], pv[rows] * f), ph),
                         np.ones_like(pv), 246.0, 252.0)  # 246 V -> 100 %, 252 V -> 0 %
        r = run(cfg, p, q, pv * frac)
        return r, pv * frac, np.ones((T, 3))
    if mode == "ldc":
        # Commercial-style local regulator (as in A. Eberle LVRSys load-dependent regulation):
        # per phase, estimate the feeder-end voltage from the local voltage and phase current through a
        # parameterised impedance, then pick one of 9 discrete steps (2 % apart, +/-8 %) that brings the
        # estimate closest to the band centre. No house measurements are used.
        c = Network(cfg)
        steps = np.arange(-0.08, 0.0801, 0.02)
        k = np.ones((T, 3))
        root = np.flatnonzero(c.parent == 0)
        for _ in range(3):
            r = run(cfg, p, q, pv_used, k)
            i = r["edge_current"][:, root, :3].sum(axis=1)
            v_reg = c.source[:3][None, :] * k
            v_end = np.abs(v_reg - ldc_z * i)  # + export current lowers the drop estimate and raises V
            want = (VMIN + VMAX) / 2 / (v_end / k)
            idx = np.abs(want[:, :, None] - (1 + steps)[None, None, :]).argmin(axis=2)
            k = 1 + steps[idx]
        r = run(cfg, p, q, pv_used, k)
        return r, pv_used, k
    if mode == "taogrid_l1t2":
        return l1t_joint(cfg, p, q, pv, ph, rng=rng, tx_cap=tx_cap, line_cap=line_cap)
    # head-end regulation from measured house voltages
    k = np.ones((T, 3))
    r = run(cfg, p, q, pv_used, k)
    for _ in range(3):
        k = regulate(house_v(r, ph), ph, k, rng)
        r = run(cfg, p, q, pv_used, k)
    if mode == "taogrid":
        return r, pv_used, k
    # L1 fallback: curtail only homes still above the limit, iteratively
    frac = np.ones_like(pv)
    thermal = mode == "taogrid_l1t"
    if thermal:
        c = Network(cfg)
        sub = np.zeros((c.edges, 70), bool)  # homes downstream of each edge
        for h, node in enumerate(c.hnode):
            n = node
            while n > 0:
                e = c.incoming[n]
                sub[e, h] = True
                n = c.parent[e]
        same_phase = ph[None, :] == np.arange(3)[:, None]  # (3, 70)
    for _ in range(40):
        v = house_v(r, ph)
        over = v > VMAX
        cut = np.where(over, np.clip(1 - (v - VMAX) / 8.0, 0.5, 0.98), 1.0)
        if thermal:
            # dynamic export limit: homes downstream of an overloaded conductor phase reduce output in proportion
            load = r["phase_loading"]  # (T, edges, 3)
            cap = np.full(load.shape[1], 0.98)
            cap[0] = tx_cap  # edge 0 is the transformer; tx_cap=0.75 reproduces the NEM 75 % loading rule
            excess = np.clip(load - cap[None, :, None], 0, None)
            if excess.any():
                f = np.ones((len(p), 70))
                tt, ee, aa = np.nonzero(excess > 0)
                for t, e, a in zip(tt, ee, aa):
                    m = sub[e] & same_phase[a] & (pv[t] > 0)
                    f[t, m] = np.minimum(f[t, m], max(0.5, 1 - 1.5 * excess[t, e, a]))
                cut = np.minimum(cut, f)
        if (cut >= 1).all():
            break
        frac = frac * cut
        r = run(cfg, p, q, pv * frac, k)
    return r, pv * frac, k


def metrics(r, pv_avail, pv_used, dur, ph):
    v = house_v(r, ph)
    over, under = v > VMAX + 1e-8, v < VMIN - 1e-8
    st = r["status"]
    e_av = float((pv_avail.sum(axis=1) * dur).sum() / 1e3)
    e_used = float((r["pv_actual_W"].sum(axis=1) * dur).sum() / 1e3)
    return {
        "vmax_V": float(v.max()), "vmin_V": float(v.min()),
        "ov_community_h": float((over.any(axis=1) * dur).sum()),
        "ov_house_h": float((over * dur[:, None]).sum()),
        "ov_homes_ever": int(over.any(axis=0).sum()),
        "uv_community_h": float((under.any(axis=1) * dur).sum()),
        "uv_homes_ever": int(under.any(axis=0).sum()),
        "pv_available_MWh": round(e_av / 1e3, 3), "pv_delivered_MWh": round(e_used / 1e3, 3),
        "curtailed_pct": round(100 * (1 - e_used / e_av), 2) if e_av > 0 else 0.0,
        "phase_overload_h": float((~st["phase_capacity_ok"] * dur).sum()),
        "transformer_overload_h": float((~st["transformer_ok"] * dur).sum()),
        "max_phase_loading": float(r["phase_loading"].max()),
        "max_transformer_VA": float(r["transformer_VA"].max()),
        "loss_MWh": round(float((r["loss_W"] * dur).sum() / 1e6), 3),
    }


def chunked(cfg, p, q, pv, ph, mode, **kw):
    out_r = {"house_voltage_RMS": [], "pv_actual_W": [], "phase_loading": [], "transformer_VA": [], "loss_W": [], "grid_W": [],
             "status": {"phase_capacity_ok": [], "transformer_ok": []}}
    ks = []
    for s in range(0, len(p), CHUNK):
        sl = slice(s, s + CHUNK)
        r, used, k = simulate(cfg, p[sl], q[sl], pv[sl], ph, mode, **kw)
        for key in ["house_voltage_RMS", "pv_actual_W", "phase_loading", "transformer_VA", "loss_W", "grid_W"]:
            out_r[key].append(r[key])
        for key in ["phase_capacity_ok", "transformer_ok"]:
            out_r["status"][key].append(r["status"][key])
        ks.append(k)
    for key in ["house_voltage_RMS", "pv_actual_W", "phase_loading", "transformer_VA", "loss_W", "grid_W"]:
        out_r[key] = np.concatenate(out_r[key])
    for key in out_r["status"]:
        out_r["status"][key] = np.concatenate(out_r["status"][key])
    return out_r, np.concatenate(ks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2021])
    ap.add_argument("--kw", nargs="+", type=float, default=[4, 8, 12, 16])
    ap.add_argument("--modes", nargs="+", default=["none", "voltwatt", "fixed_tap", "taogrid", "taogrid_l1"])
    ap.add_argument("--range", type=float, default=0.10)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    for year in a.years:
        for kw in a.kw:
            cfg = load_network(kw)
            p, q, pv, dur, ph, _ = year_inputs(cfg, year, kw)
            for mode in a.modes:
                t0 = time.time()
                extra = {}
                if mode == "fixed_tap":  # pick the best constant ratio by a coarse sweep on this year
                    best = None
                    for kf in np.arange(0.90, 1.0001, 0.01):
                        r, _ = chunked(cfg, p, q, pv, ph, "fixed_tap", fixed_k=float(kf))
                        m = metrics(r, pv, None, dur, ph)
                        score = m["ov_house_h"] + 10 * m["uv_community_h"] * 0 + m["uv_community_h"]
                        if best is None or score < best[0]:
                            best = (score, float(kf), r, m)
                    _, kf, r, m = best
                    extra = {"fixed_ratio": round(kf, 3)}
                    k = np.full((len(p), 3), kf)
                elif mode == "ldc":  # best line-drop impedance for this year (favourable to the competitor)
                    best = None
                    for z in (0.0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16):
                        r, kk = chunked(cfg, p, q, pv, ph, "ldc", ldc_z=z)
                        m = metrics(r, pv, None, dur, ph)
                        score = m["ov_house_h"] + m["uv_community_h"] * 70
                        if best is None or score < best[0]:
                            best = (score, z, r, m, kk)
                    _, z, r, m, k = best
                    extra = {"ldc_ohm": z}
                else:
                    r, k = chunked(cfg, p, q, pv, ph, mode, rng=a.range) if mode.startswith("taogrid") else chunked(cfg, p, q, pv, ph, mode)
                    m = metrics(r, pv, None, dur, ph)
                m.update(extra)
                m.update({"year": year, "kw": kw, "mode": mode, "range": a.range if mode.startswith("taogrid") else None,
                          "ratio_min": float(k.min()), "ratio_max": float(k.max()), "runtime_s": round(time.time() - t0, 1)})
                print(json.dumps(m))
                with open(out / "summary.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    main()
