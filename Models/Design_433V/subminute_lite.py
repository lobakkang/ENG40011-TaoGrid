"""Cloud transients at 1 s with the network-adaptive controller on the 433 V networks (repeats T30 and T45).

Same loop as Models/Baselines/subminute_l1t.py: NLR (formerly NREL) Oahu 1-s GHI, 60 days, 09:00-15:00, each home on
one of the 17 sensors, loads from the 2025 15-minute series. Every 60 s L2 runs the TaoGrid controller (lite.control,
every home reports its voltage, sensitivities taken from the plant, section estimate with the head measured, restore by
prediction; --learnv 2: the table and the feeder-phase map learned by
learn_s2.py, as the final design) for the PV available at that second, with the 1.5 V allowance (control limit 250.5 V). It returns an
export limit per home and, on Package B, the regulator ratio, which is applied at once at the update.
Export limits are lowered at once and raised only after 15 min of headroom (hold). Each inverter also applies its local
Volt-Watt from 253 V (100 %) to 259 V (0 %) within the second. Package A uses fixed power factor 0.90 while exporting.
Voltages are judged per second and as 10-min means, loadings as 10-min means (thermal time constants of minutes).

Usage: python subminute_lite.py B2 --pkg A --kw 16 --day0 0 --days 6 [--adopt 0.5 --seed 1] --out results/sub/x.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite  # noqa: E402
from lite import ts, ex, M, feeder_groups, RNG  # noqa: E402
sys.path.insert(0, str(M / "Test_Protocol"))
import subminute_closed_loop as sm  # noqa: E402

UPDATE, HOLD, VLIM, CTRL_V = 60, 15 * 60, 252.0, 250.5
DIAG = {}                     # last day's ten-minute means, for diagnosis
VW_START, VW_END = 253.0, 259.0


def local_vw(cfg, p, q, used, k, ph):
    r = ts.run(cfg, p, q, used, k)
    v = ts.house_v(r, ph)
    rows = np.flatnonzero((v > VW_START).any(axis=1))
    if len(rows) == 0:
        return r, used
    frac = ts.vw_settle(lambda rr, f: ts.house_v(ts.run(cfg, p[rows[rr]], q[rows[rr]], used[rows[rr]] * f, k[rows[rr]]), ph),
                        np.ones((len(rows), 70)), VW_START, VW_END)
    used = used.copy(); used[rows] = used[rows] * frac
    return ts.run(cfg, p, q, used, k), used


def run_day(cfg, ph, grp, feeder, heads, S, rng, g, doy, kw, ratio, p15, q15, has, env=0, hybrid=False, floor=0.0, ctrl_v=CTRL_V, qhold=False, hold=HOLD, robust=False):
    n = g.shape[0]
    sensor = np.array([i % g.shape[1] for i in range(70)])
    pv = g[:, sensor] * ratio * kw * has[None, :]
    t15 = (9 * 4 + np.arange(n) // 900).astype(int)
    base = (doy - 1) * 96
    p = np.zeros((n, 70, 3)); q = np.zeros((n, 70, 3))
    p[:, np.arange(70), ph] = p15[base + t15]; q[:, np.arange(70), ph] = q15[base + t15]
    upd = np.arange(0, n, UPDATE)
    # env > 0: the limits are set for the highest PV of each home in the last env seconds, so a cloud that clears
    # between two updates cannot push a home above the band (the limit was not released during the shade)
    pvc = pv[upd] if env <= 0 else np.stack([pv[max(0, s - env): s + 1].max(axis=0) for s in upd])
    if floor > 0:             # never below the output at this irradiance (W/m2), so a sky brighter than the last
        pvc = np.maximum(pvc, floor * ratio * kw * has[None, :])     # 15 minutes cannot lift a home above the band
    ts.VMAX = CTRL_V
    try:
        if hybrid:
            # regulator from the output at the update (protects 216 V now), limits for the 15-minute peak at that ratio
            # (a clearing cloud cannot lift a home above 252 V before the next update)
            _, _, kk = lite.control(cfg, p[upd], q[upd], pv[upd], ph, grp=grp, feeder=feeder, heads=heads, metered=np.arange(70),
                                    report=False, rng=rng, margin=0.0, S=S, rho=0.0, headexact=True, guard="pred")
            ts.VMAX = ctrl_v
            _, want_used, _ = lite.control(cfg, p[upd], q[upd], pvc, ph, grp=grp, feeder=feeder, heads=heads, metered=np.arange(70),
                                           report=False, rng=rng, margin=0.0, S=S, rho=0.0, headexact=True, guard="pred", k_fixed=kk)
        else:
            _, want_used, kk = lite.control(cfg, p[upd], q[upd], pvc, ph, grp=grp, feeder=feeder, heads=heads, metered=np.arange(70),
                                            report=False, rng=rng, margin=0.0, S=S, rho=0.0, headexact=True, guard="pred")
    finally:
        ts.VMAX = VLIM
    want = np.where(want_used < pvc - 1.0, want_used, np.inf)
    if robust and ex.STATE["tan"] == 0.0:
        # worst case between updates: every home may be anywhere between 0 and its limit (or its 15-min peak), and on an
        # unbalanced feeder a home on another phase going to 0 can lift a home through the neutral. Bound each home's
        # voltage by the voltage with no PV plus only the positive sensitivities, and cut the homes that raise it
        z = np.zeros_like(pvc)
        v0 = ts.house_v(ts.run(cfg, p[upd], q[upd], z, kk), ph)
        Sp = np.clip(S, 0.0, None)
        u = np.where(np.isfinite(want), np.minimum(want, pvc), pvc)
        for _ in range(40):
            bound = v0 + u @ Sp.T
            e = np.clip(bound - (VLIM - 0.3), 0.0, None)
            if not (e > 0).any():
                break
            on = (u > 1.0).astype(float)
            den = on @ (Sp ** 2).T
            w = np.divide(e, den, out=np.zeros_like(e), where=den > 0)
            u = np.clip(u - 1.2 * (w @ Sp) * on, 0.0, None)
        want = np.where(u < pvc - 1.0, u, np.inf)
    cap = want[0].copy(); held = np.zeros(70)
    V = np.empty((n, 70)); TX = np.empty(n); LN = np.empty(n); E = 0.0
    PO = np.empty(n); KS = np.empty((n, 3))                     # per second: PV delivered (W) and regulator ratio, for traces
    caps = np.empty((len(upd), 70))
    for j, s in enumerate(upd):
        if j:
            w = want[j]
            lower, higher = w < cap, w > cap
            cap = np.where(lower, w, cap); held[lower | ~higher] = 0
            held[higher] += UPDATE
            go = higher & (held >= hold)
            cap = np.where(go, w, cap); held[go] = 0
        caps[j] = cap
        sl = slice(s, min(s + UPDATE, n))
        k = np.repeat(kk[j][None, :], sl.stop - sl.start, axis=0)
        used = np.minimum(pv[sl], cap[None, :])
        tan = ex.STATE["tan"]
        if qhold and tan > 0:
            # reactive power set-point held until the next update: the absorption the limits were computed with, so
            # a home left in sun does not lose the absorption of its shaded neighbours (inverter fixed-var mode)
            qset = tan * np.minimum(pvc[j], np.where(np.isfinite(want[j]), want[j], pvc[j]))   # the controller's target
            qs = q[sl].copy()
            on = pv[sl] > 0
            qs[:, np.arange(70), ph] += np.where(on, qset[None, :], 0.0)
            ex.STATE["tan"] = 0.0
            try:
                r, used = local_vw(cfg, p[sl], qs, used, k, ph)
            finally:
                ex.STATE["tan"] = tan
        else:
            r, used = local_vw(cfg, p[sl], q[sl], used, k, ph)
        V[sl] = ts.house_v(r, ph)
        L = r["phase_loading"].max(axis=2)
        TX[sl] = L[:, 0]; LN[sl] = L[:, 1:].max(axis=1)
        E += float(r["pv_actual_W"][:, :70].sum()) / 3.6e9
        PO[sl] = r["pv_actual_W"][:, :70].sum(axis=1); KS[sl] = k
    w10 = (n // 600) * 600
    m10 = V[:w10].reshape(-1, 600, 70).mean(axis=1)
    DIAG.update(m10=m10, cap=cap, caps=caps, kk=kk, pvc=pvc, upd=upd, V=V, pv=pv, want=want, pv_out=PO, k_s=KS)
    tx10 = TX[:w10].reshape(-1, 600).mean(axis=1); ln10 = LN[:w10].reshape(-1, 600).mean(axis=1)
    return {"over_s": int((V > VLIM + 1e-8).any(axis=1).sum()), "under_s": int((V < ts.VMIN - 1e-8).any(axis=1).sum()),
            "vmax": float(V.max()), "vmin": float(V.min()), "trip264_s": int((V > 264.0).any(axis=1).sum()),
            "over10_windows": int((m10 > VLIM + 1e-8).any(axis=1).sum()), "under10_windows": int((m10 < ts.VMIN - 1e-8).any(axis=1).sum()),
            "windows": int(len(m10)), "max10": float(m10.max()), "min10": float(m10.min()),
            "tx_over_s": int((TX > 1.0).sum()), "tx_max": float(TX.max()), "tx10_over_windows": int((tx10 > 1.0).sum()), "tx10_max": float(tx10.max()),
            "line_over_s": int((LN > 1.0).sum()), "line_max": float(LN.max()), "line10_over_windows": int((ln10 > 1.0).sum()),
            "line10_max": float(ln10.max()), "pv_MWh": E, "pv_avail_MWh": float(pv.sum()) / 3.6e9, "seconds": int(n)}


def main():
    global VW_START, VW_END
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--pkg", choices=["A", "B"], required=True)
    ap.add_argument("--kw", type=float, required=True)
    ap.add_argument("--day0", type=int, default=0)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", type=int, default=0, help="limits for the highest PV of the last ENV seconds (0: PV at the update)")
    ap.add_argument("--only", default="", help="comma-separated day file names to run")
    ap.add_argument("--hybrid", type=int, default=0, help="1: regulator from the present output, limits from the --env peak")
    ap.add_argument("--floor", type=float, default=0.0, help="limits for at least the output at this irradiance, W/m2")
    ap.add_argument("--ctrlv", type=float, default=CTRL_V, help="control limit of the export limits in the hybrid rule, V")
    ap.add_argument("--qhold", type=int, default=0, help="1: reactive set-point held between updates instead of a fixed power factor")
    ap.add_argument("--hold", type=int, default=HOLD, help="seconds of headroom before a limit is raised")
    ap.add_argument("--robust", type=int, default=0, help="1: limits also bounded by the positive sensitivities (no fixed power factor)")
    ap.add_argument("--vw", type=float, default=VW_START, help="start of the inverters' Volt-Watt curve, V (100 %% below, 0 %% at +6 V)")
    ap.add_argument("--vwspan", type=float, default=6.0, help="width of the Volt-Watt curve, V")
    ap.add_argument("--learnv", type=int, default=0, choices=[0, 2],
                    help="2: the table AND the feeder-phase map learned by learn_s2.py (7 days, 0.5 V), as the final design, instead of the plant's")
    a = ap.parse_args()
    VW_START, VW_END = a.vw, a.vw + a.vwspan
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(out.read_text()) if out.exists() else {"net": a.net, "pkg": a.pkg, "kw": a.kw, "adopt": a.adopt, "seed": a.seed, "env": a.env, "days": {}}
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}_433.json"
    rng = 0.10 if a.pkg == "B" else 0.0
    ex.STATE["tan"] = float(np.tan(np.arccos(0.9))) if a.pkg == "A" else 0.0
    cfg = ts.load_network(a.kw)
    d = np.load(M / "Tier1_Validation" / "inputs" / "hybrid_2025_15min.npz")
    ph = np.array(["ABC".index(h["phase"]) for h in cfg["houses"]])
    ex.STATE["ph"] = ph
    feeder, heads, grp = feeder_groups(cfg, ph)
    has = np.ones(70, bool)
    if a.adopt < 1:
        has[:] = False
        has[np.random.default_rng(a.seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
    p15, q15 = d["load_household_W"], d["load_Q095_var"]
    gm = d["ghi_Wm2"] > 200
    ratio = float(np.median(d["SB4_NS_ac_unit_W"][gm] / 4.0 / d["ghi_Wm2"][gm]))
    p_y, q_y, pv_y, _, _, _ = ts.year_inputs(cfg, 2025, a.kw)
    S = lite.sensitivity(cfg, p_y, q_y, pv_y * has[None, :], ph)
    if a.learnv == 2:                                  # final design (28 November 2026): learned table and learned map
        import learn_s2
        S0 = S
        S, g_l, rec = learn_s2.learned(cfg, p_y, q_y, pv_y * has[None, :], ph, grp, heads, 7, 0.5, kc=0.93 if rng else 1.0,
                                       seed=a.seed, variant="all")
        js = (pv_y * has[None, :]).max(axis=0) > 0
        state["learnv"] = 2
        state["learn_corr"] = round(float(np.corrcoef(S[:, js].ravel(), S0[:, js].ravel())[0, 1]), 4)
        state["learn_map_accuracy"] = rec["map_accuracy"]
        grp, feeder = g_l, g_l // 3
    for i, (name, doy, g) in enumerate(sm.days()):
        if i < a.day0 or i >= a.day0 + a.days or name in state["days"] or (a.only and name not in a.only.split(",")):
            continue
        t0 = time.time()
        state["days"][name] = run_day(cfg, ph, grp, feeder, heads, S, rng, g, doy, a.kw, ratio, p15, q15, has, a.env, bool(a.hybrid), a.floor, a.ctrlv, bool(a.qhold), a.hold, bool(a.robust))
        out.write_text(json.dumps(state, indent=1))
        print(name, round(time.time() - t0), json.dumps({k: round(v, 2) for k, v in state["days"][name].items()}), flush=True)


if __name__ == "__main__":
    main()
