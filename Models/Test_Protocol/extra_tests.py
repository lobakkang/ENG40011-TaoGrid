"""Additional route-3 tests for the test protocol, on the Existing System benchmark (2021 inputs unless stated).

  hosting   FS02: largest uniform PV size per home with zero voltage and thermal violations, for the unchanged
            feeder ('none') and for TaoGrid regulation without curtailment ('taogrid')
  neutral   FS01/FS03: neutral-conductor loading and voltage unbalance factor (VUF) under the revised L1t
            (taogrid_l1t2), which limits phase currents only
  margin    FS07: measurement error and one-interval (15 min) delay. The regulator setpoint is computed from house
            voltages with meter error (uniform +/- e V) and applied one interval late; the band is tightened by m V
            on both sides. Finds the smallest m with zero violations.
Usage: python extra_tests.py hosting|neutral|margin   (results appended to results/extra_tests.jsonl)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "Tier1_Validation"
sys.path.insert(0, str(T1)); sys.path.insert(0, str(T1 / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def log(row):
    print(json.dumps(row), flush=True)
    with open(OUT / "extra_tests.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def hosting(year=2021):
    for mode, sizes in (("none", (1.5, 2.0, 2.5, 3.0, 3.5)), ("taogrid", (5.0, 5.5, 6.0))):
        for kw in sizes:
            cfg = ts.load_network(kw)
            p, q, pv, dur, ph, _ = ts.year_inputs(cfg, year, kw)
            r, k = ts.chunked(cfg, p, q, pv, ph, mode, rng=0.10) if mode != "none" else ts.chunked(cfg, p, q, pv, ph, mode)
            m = ts.metrics(r, pv, None, dur, ph)
            log({"test": "hosting", "year": year, "mode": mode, "kw": kw, **{x: m[x] for x in (
                "ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "vmax_V", "vmin_V",
                "max_phase_loading", "pv_delivered_MWh")}})


def neutral(year=2021):
    for kw in (4.0, 8.0, 10.0, 12.0):
        cfg = ts.load_network(kw)
        p, q, pv, dur, ph, _ = ts.year_inputs(cfg, year, kw)
        nmax, vuf, vuf_h, over_n = 0.0, 0.0, 0.0, 0.0
        for s in range(0, len(p), ts.CHUNK):
            sl = slice(s, s + ts.CHUNK)
            mode = "taogrid_l1t2" if kw > 5 else "taogrid"
            r, _, _ = ts.simulate(cfg, p[sl], q[sl], pv[sl], ph, mode, rng=0.10)
            nd = r["neutral_domain_ratio"][:, 1:71]          # main cables
            nmax = max(nmax, float(nd.max()))
            over_n += float(((nd > 1.0).any(axis=1) * dur[sl]).sum())
            v = r["VUF_percent"][:, 1:]                      # every node except the source
            vuf = max(vuf, float(v.max()))
            vuf_h += float(((v > 1.3).any(axis=1) * dur[sl]).sum())
        log({"test": "neutral_vuf", "year": year, "kw": kw, "mode": mode, "max_neutral_loading": nmax,
             "neutral_overload_h": over_n, "max_vuf_pct": vuf, "hours_vuf_above_1p3": vuf_h})


def regulate_noisy(v, ph, k_prev, margin, err, rng):
    vn = v + rng.uniform(-err, err, v.shape) if err > 0 else v
    return ts.regulate(vn, ph, k_prev, 0.10, margin=1.0 + margin)


def margin_test(year=2021):
    rng = np.random.default_rng(7)
    for kw in (4.0, 6.0):
        cfg = ts.load_network(kw)
        p, q, pv, dur, ph, _ = ts.year_inputs(cfg, year, kw)
        for err, delay in ((0.0, 0), (1.2, 0), (0.0, 1), (1.2, 1)):
            for m in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0):
                ov = uv = 0.0; vmax = 0.0; vmin = 999.0
                k_last = np.ones(3)
                for s in range(0, len(p), ts.CHUNK):
                    sl = slice(s, s + ts.CHUNK)
                    k = np.ones((len(p[sl]), 3))
                    r = ts.run(cfg, p[sl], q[sl], pv[sl], k)
                    for _ in range(3):
                        k = regulate_noisy(ts.house_v(r, ph), ph, k, m, err, rng)
                        r = ts.run(cfg, p[sl], q[sl], pv[sl], k)
                    if delay:
                        k_app = np.vstack([k_last[None, :], k[:-1]])  # setpoint decided one interval earlier
                        k_last = k[-1]
                        r = ts.run(cfg, p[sl], q[sl], pv[sl], k_app)
                    v = ts.house_v(r, ph)
                    ov += float(((v > ts.VMAX + 1e-8).any(1) * dur[sl]).sum())
                    uv += float(((v < ts.VMIN - 1e-8).any(1) * dur[sl]).sum())
                    vmax = max(vmax, float(v.max())); vmin = min(vmin, float(v.min()))
                log({"test": "margin", "year": year, "kw": kw, "meter_error_V": err, "delay_intervals": delay,
                     "margin_V": m, "ov_h": ov, "uv_h": uv, "vmax": vmax, "vmin": vmin})
                if ov == 0 and uv == 0:
                    break


def vuf_base(year=2021):
    """Voltage unbalance without TaoGrid: no PV, and 4 kWp per home without control."""
    for kw, zero_pv in ((4.0, True), (4.0, False)):
        cfg = ts.load_network(kw)
        p, q, pv, dur, ph, _ = ts.year_inputs(cfg, year, kw)
        if zero_pv:
            pv = pv * 0.0
        vuf, vuf_h = 0.0, 0.0
        for s in range(0, len(p), ts.CHUNK):
            sl = slice(s, s + ts.CHUNK)
            r = ts.run(cfg, p[sl], q[sl], pv[sl])
            v = r["VUF_percent"][:, 1:]
            vuf = max(vuf, float(v.max())); vuf_h += float(((v > 1.3).any(axis=1) * dur[sl]).sum())
        log({"test": "vuf_base", "year": year, "kw": 0.0 if zero_pv else kw, "mode": "none", "max_vuf_pct": vuf,
             "hours_vuf_above_1p3": vuf_h})


def phase_power(r):
    v1 = r["node_voltage"][:, 1, :3] - r["node_voltage"][:, 1, 3:4]
    return np.real(v1 * np.conj(r["edge_current"][:, 0, :3]))  # W per phase through the regulator, + = import


def local_comp(year=2021, fit_year=2022):
    """L2 setpoint one interval late, corrected locally by the regulator from the change in its own phase power
    since the setpoint was issued: k_applied(t) = k_L2(t-1) + g_a * (P_a(t) - P_a(t-1)). The gain g_a is fitted on
    another year. This represents a fast local loop under a slow supervisory setpoint."""
    rng = np.random.default_rng(11)
    for kw in (4.0, 6.0):
        d = np.load(HERE.parent / "AI_Models" / "vest" / "data" / f"vest_{fit_year}_{kw:g}.npz")
        P = d["P"].sum(axis=1); k = d["k"]
        dP, dk = np.diff(P, axis=0), np.diff(k, axis=0)
        g = np.array([np.dot(dP[:, a], dk[:, a]) / np.dot(dP[:, a], dP[:, a]) for a in range(3)])
        r2 = [1 - np.sum((dk[:, a] - g[a] * dP[:, a]) ** 2) / np.sum((dk[:, a] - dk[:, a].mean()) ** 2) for a in range(3)]
        cfg = ts.load_network(kw)
        p, q, pv, dur, ph, _ = ts.year_inputs(cfg, year, kw)
        for m in (0.0, 1.0, 2.0, 3.0, 4.0):
            ov = uv = 0.0; vmax = 0.0; vmin = 999.0
            k_last = np.ones(3); p_last = None
            for s in range(0, len(p), ts.CHUNK):
                sl = slice(s, s + ts.CHUNK)
                kk = np.ones((len(p[sl]), 3))
                r = ts.run(cfg, p[sl], q[sl], pv[sl], kk)
                for _ in range(3):
                    kk = regulate_noisy(ts.house_v(r, ph), ph, kk, m, 1.2, rng)
                    r = ts.run(cfg, p[sl], q[sl], pv[sl], kk)
                Pa = phase_power(r)
                k_prev = np.vstack([k_last[None, :], kk[:-1]])
                P_prev = np.vstack([(Pa[:1] if p_last is None else p_last[None, :]), Pa[:-1]])
                k_app = np.clip(k_prev + g[None, :] * (Pa - P_prev), 0.9, 1.1)
                k_last, p_last = kk[-1], Pa[-1]
                r = ts.run(cfg, p[sl], q[sl], pv[sl], k_app)
                v = ts.house_v(r, ph)
                ov += float(((v > ts.VMAX + 1e-8).any(1) * dur[sl]).sum())
                uv += float(((v < ts.VMIN - 1e-8).any(1) * dur[sl]).sum())
                vmax = max(vmax, float(v.max())); vmin = min(vmin, float(v.min()))
            log({"test": "local_comp", "year": year, "fit_year": fit_year, "kw": kw, "meter_error_V": 1.2,
                 "delay_intervals": 1, "gain_per_kW": (g * 1e3).tolist(), "fit_r2": [float(x) for x in r2],
                 "margin_V": m, "ov_h": ov, "uv_h": uv, "vmax": vmax, "vmin": vmin})
            if ov == 0 and uv == 0:
                break


def make_stepped(step):
    """Regulator with 9 discrete steps (+/-4 x step) instead of a continuous ratio (LVRSys: +/-6 % in 1.5 %,
    +/-8 % in 2 %, +/-10 % in 2.5 %). Picks the feasible step nearest to 1; if none is feasible, the step that
    protects the chosen limit."""
    steps = 1 + step * np.arange(-4, 5)

    def regulate_q(vh, ph, k_prev, rng, margin=1.0, protect="upper"):
        k = np.ones((len(vh), 3))
        for a in range(3):
            m = ph == a
            vmax = vh[:, m].max(axis=1) / k_prev[:, a]
            vmin = vh[:, m].min(axis=1) / k_prev[:, a]
            hi = ((ts.VMAX - margin) / vmax)[:, None]; lo = ((ts.VMIN + margin) / vmin)[:, None]
            S = steps[None, :]
            feas = (S <= hi) & (S >= lo)
            near = np.where(feas, np.abs(S - 1), np.inf).argmin(axis=1)
            below_hi = np.where(S <= hi, S, -np.inf).max(axis=1)
            above_lo = np.where(S >= lo, S, np.inf).min(axis=1)
            if protect == "upper":
                fb = np.where(np.isfinite(below_hi), below_hi, steps[0])
            else:
                fb = np.where(np.isfinite(above_lo), above_lo, steps[-1])
            k[:, a] = np.where(feas.any(axis=1), steps[near], fb)
        return k
    return regulate_q


def stepped(year=2021):
    original = ts.regulate
    for step, label in ((0.015, "+/-6 % in 1.5 %"), (0.02, "+/-8 % in 2 %"), (0.025, "+/-10 % in 2.5 %")):
        ts.regulate = make_stepped(step)
        cases = [(4.0, "taogrid"), (5.0, "taogrid")] + ([(8.0, "taogrid_l1t2")] if step >= 0.02 else [])
        for kw, mode in cases:
            cfg = ts.load_network(kw)
            p, q, pv, dur, ph, _ = ts.year_inputs(cfg, year, kw)
            r, k = ts.chunked(cfg, p, q, pv, ph, mode, rng=4 * step + 1e-9)
            m = ts.metrics(r, pv, None, dur, ph)
            log({"test": "stepped", "year": year, "steps": label, "kw": kw, "mode": mode, **{x: m[x] for x in (
                "ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "vmax_V", "vmin_V",
                "pv_delivered_MWh", "curtailed_pct")}, "k_min": float(k.min()), "k_max": float(k.max())})
    ts.regulate = original


if __name__ == "__main__":
    if sys.argv[1] == "stepped":
        stepped(); sys.exit(0)
    {"hosting": hosting, "neutral": neutral, "margin": margin_test, "vuf_base": vuf_base,
     "local_comp": local_comp}[sys.argv[1]]()
