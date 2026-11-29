"""Fewer metered homes, round 2: sweep of the number of metered homes, with and without voltage reports from the inverters.

Two designs of the home side, both without a network model in the controller:
  S  sentinel only    K homes carry a metering L1 and report their voltage all day. Every other PV home has a receiver
                      that only passes the export limit to its inverter. Unseen PV homes are assumed to sit at most
                      `margin` volts above the highest seen home of their group (group = one phase of one feeder)
  L  lite receivers   as S, and each receiver also reports the terminal voltage its inverter measures while the
                      inverter runs (PV available). At night only the K metered homes are seen
  V  voltage nodes    as L, and every home reports its voltage all day (a voltage meter without current
                      transformers at the homes that have no inverter to read)
The station measures the per-phase current of the transformer secondary and of each feeder head (thermal limits).
--fix 1 adds the two measures for uneven PV uptake (only some homes have PV):
  influence   a sensitivity matrix S[i, j] = volts at home i per watt of PV at home j (here taken from the plant by
              perturbation, or with --learn DAYS learned from reported data, see learn_s.py). A seen
              home above the limit that cannot help itself (no PV, or already at zero) is brought back by the PV homes
              that influence it, least-norm share, and no PV home restores output while a home it influences is within
              1.5 V of the limit
  group bound the inverter output of a feeder-phase group, as current, may not exceed the feeder conductor cap. With
              uneven uptake a mid-feeder section can carry more than the feeder head, which the station cannot see
--rho R replaces the group bound by a section estimate (R between 0 and 1):
  order       S gives each home's place along its feeder phase: the larger its strongest coupling to another PV home
              of the group, the further out it is
  estimate    for the section feeding each PV home, current = inverter output of the homes at or beyond it, minus R
              times the share of the group's household load that an even spread would put there. The group load is
              known from the station power and the inverter outputs. R = 0 assumes no load beyond the section (always
              safe), R = 1 an even spread (no margin). Only the homes at or beyond an overloaded section are cut
--headexact 1 a section that has every home of the group at or beyond it carries the feeder-head current, which the
              station measures, so it is left to that measurement and R applies to the other sections only
--guard pred  restore rule by prediction: the PV homes that could restore 5 % are tried together, S predicts the
              voltage rise at every seen home, and only the homes that contribute to a predicted excess are held back
              (instead of holding back every PV home that influences a home within 1.5 V of the limit)
The regulator (when present) is set from the seen voltages only, with `margin` added to its own 1 V margin.
K metered homes are chosen feeder end first: round 1 takes the home with the highest peak-PV voltage of each group
(worst group first), round 2 the second highest, and so on, K = 70 meters every home.
Results are judged on the true voltages and loadings of every home and conductor.

Time steps are independent, so each step leaves the iteration once its limits are settled (same fixed point as
tier1_study.l1t_joint, much less computing).

Usage: python lite.py B1 --ctrl reg_l1t --design S --K 3 9 18 --margins 0.5 1 --kws 8 16 [--adopt 0.5 --seeds 1 2 3]
       [--pf 0.9] [--out results/lite/x.jsonl]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hp  # noqa: E402,F401
import explore as ex  # noqa: E402  (patches tier1_study.run for inverter reactive power)
from sparse import feeder_groups, Network  # noqa: E402

ts = ex.ts
M = ex.M
CHUNK = int(os.environ.get("LITE_CHUNK", ts.CHUNK))   # time steps per solve, smaller uses less memory, same result
RNG = {"l1t": 0.0, "reg_l1t": 0.10}


def pick_metered(cfg, p, q, pv, ph, grp, K):
    """K metered homes, feeder end first (see the module text)."""
    if K >= 70:
        return np.arange(70)
    t = np.argsort(pv.sum(axis=1))[-96:]
    v = ts.house_v(ex._run(cfg, p[t], q[t], pv[t]), ph).mean(axis=0)
    order = {g: list(np.flatnonzero(grp == g)[np.argsort(-v[grp == g])]) for g in np.unique(grp)}
    out, rnd = [], 0
    while len(out) < K:
        cand = [order[g][rnd] for g in order if rnd < len(order[g])]
        out += sorted(cand, key=lambda h: -v[h])[:K - len(out)]
        rnd += 1
    return np.array(sorted(out), dtype=int)


def regulate_seen(v, vis, ph, k_prev, rng, margin, protect, v_lo=None):
    """tier1_study.regulate on the seen homes only. A phase with no seen home keeps ratio 1. v_lo: lower bounds of the
    voltages (estimated silent homes), used for the lower limit."""
    v_lo = v if v_lo is None else v_lo
    k = np.ones((len(v), 3))
    if rng == 0:
        return k
    for a in range(3):
        m = ph == a
        vmax = np.where(vis[:, m], v[:, m], -np.inf).max(axis=1) / k_prev[:, a]
        vmin = np.where(vis[:, m], v_lo[:, m], np.inf).min(axis=1) / k_prev[:, a]
        none = ~vis[:, m].any(axis=1)
        vmax[none] = vmin[none] = 240.0
        hi = (ts.VMAX - margin) / vmax
        lo = (ts.VMIN + margin) / vmin
        target = np.where(hi >= lo, np.clip(1.0, lo, hi), hi if protect == "upper" else lo)
        k[:, a] = np.where(none, 1.0, np.clip(target, 1 - rng, 1 + rng))
    return k


def sensitivity(cfg, p, q, pv, ph):
    """S[i, j]: volts at home i per watt of PV output at home j, by perturbation at the step of highest PV with
    every PV home at 60 % of its available output (regulator ratio 1)."""
    t = int(np.argmax(pv.sum(axis=1)))
    base = 0.6 * pv[t]
    js = np.flatnonzero(base > 0)
    step = np.minimum(1000.0, 0.5 * base[js])
    pvs = np.repeat(base[None, :], len(js) + 1, axis=0)
    pvs[np.arange(len(js)) + 1, js] -= step
    n = len(js) + 1
    v = ts.house_v(ts.run(cfg, np.repeat(p[t][None], n, axis=0), np.repeat(q[t][None], n, axis=0), pvs), ph)
    S = np.zeros((70, 70))
    S[:, js] = ((v[0][None, :] - v[1:]) / step[:, None]).T
    return S


QUIET_STUCK = True         # a silent home above the limit is relieved through its neighbours (--quietstuck 0: left to its own Volt-Watt)
ENV_MARGIN = 0.5           # spare added to the learned envelopes of a dark feeder phase, V
GB_ALLOW = 1.0              # allowance below (above) the lowest (highest) reporting home of a feeder phase for a silent home, V
UNSEEN_ALLOW = 0.0          # extra allowance for homes that do not report (set by --silent, 1 V as in Section 3.5)


def control(cfg, p, q, pv, ph, grp, feeder, heads, metered, report, rng, margin, tx_cap=0.98, line_cap=0.98, iters=60, S=None,
            rho=None, headexact=False, guard="band", edges=False, k_fixed=None, sest=None, vwlocal=None):
    """edges=True gives the controller the loading of every conductor (a controller that owns a network model).
    k_fixed (T x 3): regulator ratios given from outside, the controller then sets the export limits only."""
    T = len(p)
    is_m = np.zeros(70, bool); is_m[metered] = True
    vis = is_m[None, :] | (report & (pv > 0))
    ph_of_g = np.array([ph[grp == g][0] for g in range(9)])
    if S is not None:
        rating = Network(cfg).phase_rating[heads[feeder]]          # feeder conductor rating of each home's feeder, A
        Spos = np.clip(S, 0.0, None)
        d = np.where(np.diag(S) > 0, np.diag(S), np.inf)
        infl = (S >= 0.1 * d[None, :]) | np.eye(70, dtype=bool)       # infl[i, j]: home i is influenced by PV home j
    if S is not None and rho is not None:
        net = Network(cfg)
        bus = net.child[0]
        has_pv = np.abs(S).max(axis=0) > 0
        pos = np.zeros(70)
        for g in range(9):
            js = np.flatnonzero((grp == g) & has_pv)
            for i in np.flatnonzero(grp == g):
                o = js[js != i]
                pos[i] = S[i, o].max() if len(o) else 0.0
        cut_home = np.flatnonzero(has_pv)                                # one section per PV home: the one feeding it
        down = (grp[None, :] == grp[cut_home][:, None]) & (pos[None, :] >= pos[cut_home][:, None] - 1e-12)   # (sections, homes)
        down[np.arange(len(cut_home)), cut_home] = True
        share = down.sum(axis=1) / np.bincount(grp, minlength=9)[grp[cut_home]]
        rho_s = np.where(share >= 1.0 - 1e-9, 1.0, rho) if headexact else np.full(len(cut_home), float(rho))

    LOW = {}
    GB = sest is not None and sest.get("mode") == "group"
    if GB:
        quiet_g = ~is_m
        lin = sest.get("lin")
        bus_g = Network(cfg).child[0]
        dark = np.array([not (~quiet_g[grp == g]).any() for g in range(9)])     # feeder phases with no reporting home
        sest = None
        vis = np.ones_like(vis)
    if sest is not None:
        # silent home devices (Section 3.5): each silent home is estimated from a reporting reference home of its
        # feeder phase (or the station bus) plus the learned sensitivity difference times the inverter outputs, plus the
        # band of residuals seen during commissioning. Upper bound for the limits, lower bound for the regulator.
        bus_b = Network(cfg).child[0]
        quiet = ~is_m
        ref = sest["ref"]
        Dm = S - np.where(ref[:, None] >= 0, S[np.maximum(ref, 0)], 0.0)
        vis = np.ones_like(vis)

    if edges:
        net_e = Network(cfg)
        sub_e = ts.downstream_mask(net_e)
        cap_e = np.full(net_e.edges, line_cap); cap_e[0] = tx_cap

    def state(rows, frac, k):
        r = ts.run(cfg, p[rows], q[rows], pv[rows] * frac, k)
        load = r["phase_loading"]
        v = ts.house_v(r, ph)
        worst = np.maximum(load[:, 0, :][:, ph] / tx_cap, load[:, heads[feeder], ph] / line_cap)
        if edges:
            rel = load / cap_e[None, :, None]
            for a in range(3):
                m = ph == a
                worst[:, m] = np.where(sub_e[None][:, :, m], rel[:, :, a][:, :, None], 0.0).max(axis=1)
        elif S is not None and rho is None:
            i_h = pv[rows] * frac / np.maximum(v, 1.0)
            i_g = np.stack([i_h[:, grp == g].sum(axis=1) for g in range(9)], axis=1)
            worst = np.maximum(worst, i_g[:, grp] / (rating[None, :] * line_cap))
        elif S is not None:
            out_w = pv[rows] * frac
            i_h = out_w / np.maximum(v, 1.0)
            nb = r["node_voltage"][:, bus, :]
            vb = nb[:, :3] - nb[:, 3:4]
            feeder_w = np.stack([np.real(vb * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1).reshape(len(v), 9)
            pv_g = np.stack([out_w[:, grp == g].sum(axis=1) for g in range(9)], axis=1)
            load_a = np.clip(feeder_w + pv_g, 0.0, None) / np.abs(vb)[:, np.arange(9) % 3]     # group household load as current
            est = i_h @ down.T.astype(float) - rho_s[None, :] * load_a[:, grp[cut_home]] * share[None, :]
            ratio = est / (rating[cut_home][None, :] * line_cap)
            worst = np.maximum(worst, np.where(down[None], ratio[:, :, None], 0.0).max(axis=1))
        if GB:
            seen = np.where(quiet_g[None], np.inf, v)
            gmin = np.stack([seen[:, grp == g].min(axis=1) for g in range(9)], axis=1) - GB_ALLOW
            seen_hi = np.where(quiet_g[None], -np.inf, v)
            gmax = np.stack([seen_hi[:, grp == g].max(axis=1) for g in range(9)], axis=1) + GB_ALLOW
            if dark.any():
                nbg = r["node_voltage"][:, bus_g, :]
                vbg = nbg[:, :3] - nbg[:, 3:4]
                fw = np.stack([np.real(vbg * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1).reshape(len(v), 9) / 1e3
                vbp = np.abs(vbg)[:, ph_of_g]
                if "loC" in lin:
                    fw3 = np.stack([fw[:, [3 * (g // 3) + j for j in range(3)]] for g in range(9)], axis=1)   # (T, 9, 3)
                    lo_e = vbp + lin["lo0"][None] + (fw3 * lin["loC"][None]).sum(axis=2)
                    hi_e = vbp + lin["hi0"][None] + (fw3 * lin["hiC"][None]).sum(axis=2)
                else:
                    lo_e = vbp + lin["lo0"][None] + lin["lo1"][None] * fw
                    hi_e = vbp + lin["hi0"][None] + lin["hi1"][None] * fw
                gmin = np.where(dark[None], lo_e, gmin); gmax = np.where(dark[None], hi_e, gmax)
            LOW["v"] = np.where(quiet_g[None], gmin[:, grp], v)
            LOW["vh"] = np.where(quiet_g[None], gmax[:, grp], v)
            return LOW["vh"], worst
        if sest is not None:
            nb = r["node_voltage"][:, bus_b, :]
            vb = np.abs(nb[:, :3] - nb[:, 3:4])
            out = pv[rows] * frac
            base = np.where(ref[None] >= 0, v[:, np.maximum(ref, 0)], vb[:, ph])
            vh = base + np.where(quiet[None], pv[rows], out) @ Dm.T + sest["hi"]
            vl = base + np.where(quiet[None], 0.0, out) @ Dm.T + sest["lo"]
            LOW["v"] = np.where(quiet[None], vl, v)
            return np.where(quiet[None], vh, v), worst
        return v, worst

    def helpers(v, vs, f, pvr):
        """Extra cut on the PV homes that influence a seen home stuck above the limit, and the highest seen voltage
        among the homes each PV home influences (for the restore rule)."""
        if S is None:
            return 1.0, np.full_like(v, -np.inf)
        stuck = vs & (v > ts.VMAX) & ((pvr <= 0) | (f < 0.02) | (quiet_g[None] if GB and QUIET_STUCK else False))
        e = np.where(stuck, v - ts.VMAX, 0.0)
        out_w = pvr * f
        avail = (out_w > 1.0).astype(float)
        den = avail @ (Spos ** 2).T
        w = np.divide(e, den, out=np.zeros_like(e), where=den > 0)
        d_w = (w @ Spos) * avail
        cut_x = np.clip(1 - 1.2 * d_w / np.maximum(out_w, 1.0), 0.5, 1.0)
        vg = np.where(infl[None], np.where(vs, v, -np.inf)[:, :, None], -np.inf).max(axis=1)
        return cut_x, vg

    def seen_v(v, vs):
        """Voltage the controller assigns to each home: its own when seen, else the highest seen home of its group
        (of its phase, then of the network, when the group has no seen home) plus the margin."""
        masked = np.where(vs, v, -np.inf)
        vg = np.stack([masked[:, grp == g].max(axis=1) for g in range(9)], axis=1)
        vp = np.stack([masked[:, ph == a].max(axis=1) for a in range(3)], axis=1)
        va = masked.max(axis=1)
        vg = np.where(np.isfinite(vg), vg, vp[:, ph_of_g])
        vg = np.where(np.isfinite(vg), vg, va[:, None])
        vg = np.where(np.isfinite(vg), vg, 240.0)
        return np.where(vs, v, vg[:, grp] + margin + UNSEEN_ALLOW)

    frac = np.ones_like(pv)
    k = np.ones((T, 3)) if k_fixed is None else np.array(k_fixed, float).copy()
    rows = np.arange(T)
    v, worst = state(rows, frac, k)
    if k_fixed is None:
        k = regulate_seen(LOW.get("vh", v), vis | GB, ph, k, rng, 1.0 + margin, "lower", LOW.get("v"))   # export limits can remove an overvoltage, only the
        v, worst = state(rows, frac, k)                                   # regulator can remove an undervoltage
    act = rows
    for it in range(iters):
        vc = seen_v(v, vis[act])
        f = frac[act]
        cut_v = np.where(vc > ts.VMAX, np.clip(1 - (vc - ts.VMAX) / 8.0, 0.7, 0.98), 1.0)
        cut_t = np.where(worst > 1.0, np.clip(1 - 1.2 * (worst - 1.0) / worst, 0.7, 0.99), 1.0)
        cut_x, vg = helpers(v, vis[act], f, pv[act])
        cut = np.minimum(np.minimum(cut_v, cut_t), cut_x)
        room = (pv[act] > 0) & (f < 1) & (vc < ts.VMAX - 1.5) & (worst < 0.97) & (cut >= 1)
        if S is not None and guard == "pred":
            step_w = 0.05 * pv[act] * room
            rise = step_w @ Spos.T
            hot = vis[act] & (v + rise > ts.VMAX - 0.2)
            room &= ~(hot[:, :, None] & (Spos[None] * step_w[:, None, :] > 0.1 * rise[:, :, None])).any(axis=1)
        else:
            room &= vg < ts.VMAX - 1.5
        new = np.where(cut < 1, f * cut, np.where(room, np.minimum(1.0, f + 0.05), f))
        moving = (np.abs(new - f).max(axis=1) >= 1e-4) | (cut < 1).any(axis=1)
        if k_fixed is None:
            moving |= ((vis[act] | GB) & (LOW.get("v", v) < ts.VMIN + 0.2)).any(axis=1) & (it < iters - 1)   # keep regulating a step with a home
        # near or below 216 V: the ratio is first set by linear scaling, which the neutral voltage on an unbalanced
        # feeder can miss, so it is corrected from the voltages measured at the new ratio
        if GB:
            new[:, quiet_g] = 1.0
        frac[act] = new
        act = act[moving]
        if len(act) == 0:
            break
        v, worst = state(act, frac[act], k[act])
        if k_fixed is None:
            k[act] = regulate_seen(LOW.get("vh", v), vis[act] | GB, ph, k[act], rng, 1.0 + margin, "lower", LOW.get("v"))
            v, worst = state(act, frac[act], k[act])
    act = rows
    v, worst = state(act, frac, k)
    for _ in range(40):  # safety pass: cut only, regulator frozen
        vc = seen_v(v, vis[act])
        cut = np.minimum(np.where(vc > ts.VMAX, np.clip(1 - (vc - ts.VMAX) / 8.0, 0.5, 0.98), 1.0),
                         np.where(worst > 1.0, np.clip(1 - 1.5 * (worst - 1.0), 0.5, 0.99), 1.0))
        cut = np.minimum(cut, helpers(v, vis[act], frac[act], pv[act])[0])
        bad = (cut < 1).any(axis=1)
        if not bad.any():
            break
        frac[act] = frac[act] * cut
        if GB:
            frac[:, quiet_g] = 1.0
        act = act[bad]
        v, worst = state(act, frac[act], k[act])
    used = pv * frac
    if vwlocal is not None:   # the field: every inverter also applies its own Volt-Watt curve (start, end) within the step
        v1 = np.full(70, vwlocal[0]); v2 = np.full(70, vwlocal[1])
        if GB:                # a silent home's inverter is in its fallback: static limit and the fallback curve 246-252 V
            v1 = np.where(quiet_g, 246.0, v1); v2 = np.where(quiet_g, 252.0, v2)
        v = ts.house_v(ts.run(cfg, p, q, used, k), ph)
        rows = np.flatnonzero((v > v1[None]).any(axis=1))
        if len(rows):
            f2 = ts.vw_settle(lambda rr, f: ts.house_v(ts.run(cfg, p[rows[rr]], q[rows[rr]], used[rows[rr]] * f, k[rows[rr]]), ph),
                              np.ones((len(rows), 70)), v1[None], v2[None])
            used = used.copy(); used[rows] = used[rows] * f2
    return ts.run(cfg, p, q, used, k), used, k


def silent_estimator(cfg, p, q, pv, ph, grp, S, quiet, days=7, seed=5):
    """Reference home and residual band of each home, from a commissioning week in which every device reported.
    Reference: the reporting home of the same feeder phase nearest in the learned order (largest mutual
    sensitivity), or the station bus (-1) when the whole feeder phase is silent. Residual: home voltage minus the
    reference voltage minus the learned sensitivity difference times the inverter outputs, over every step of the
    week (day and night), with 0.3 V added on each side."""
    n = 96 * days
    rng = np.random.default_rng(seed)
    out = pv[:n] * 0.6 * (rng.random(pv[:n].shape) >= 0.5)
    r = ts.run(cfg, p[:n], q[:n], out, np.ones((n, 3)))
    v = ts.house_v(r, ph)
    nb = r["node_voltage"][:, Network(cfg).child[0], :]
    vb = np.abs(nb[:, :3] - nb[:, 3:4])
    ref = np.full(70, -1)
    for i in np.flatnonzero(quiet):
        cand = np.flatnonzero((grp == grp[i]) & ~quiet)
        if len(cand):
            ref[i] = cand[np.argmax(S[i, cand] + S[cand, i])]
    Dm = S - np.where(ref[:, None] >= 0, S[np.maximum(ref, 0)], 0.0)
    base = np.where(ref[None] >= 0, v[:, np.maximum(ref, 0)], vb[:, ph])
    resid = v - base - out @ Dm.T
    return {"ref": ref, "lo": resid.min(axis=0) - 0.3, "hi": resid.max(axis=0) + 0.3}


def static_share(cfg, ph):
    """Each home's share of the binding rating, the static limit of the link-loss fallback (Acceptance/static_cap)."""
    tx = 0.98 * cfg["transformer"]["rating_VA"] / 70
    feeder = np.array([h["feeder"] for h in cfg["houses"][:70]])
    first = {f: next(e for e in cfg["edges"] if e["kind"] == "main" and e.get("feeder") == f) for f in (1, 2, 3)}
    cap = np.empty(70)
    for i in range(70):
        f = feeder[i]; n = int(((feeder == f) & (ph == ph[i])).sum())
        cap[i] = min(tx, 0.98 * first[f]["phase_rating_A"] * 230.0 / n)
    return cap


def group_envelopes(cfg, p, q, pv, ph, grp, heads, days=7, seed=5, stopped=False):
    """From a commissioning week in which every device reported: for each feeder phase, the lowest and the highest home
    voltage relative to the station bus voltage of its phase, as straight lines in the feeder-phase power the station
    measures (kW, import positive), shifted to envelope every step of the week with 0.5 V to spare. Used when a whole
    feeder phase stops reporting."""
    n = 96 * days
    rng = np.random.default_rng(seed)
    out = pv[:n] * 0.6 * (rng.random(pv[:n].shape) >= 0.5)
    if stopped == 1:          # the feeder phase's inverters have stopped: envelopes of load only (the week's nights)
        night = pv[:n].max(axis=1) <= 0
        out = out[night] * 0
        r = ts.run(cfg, p[:n][night], q[:n][night], out, np.ones((int(night.sum()), 3)))
        n = int(night.sum())
    else:
        r = ts.run(cfg, p[:n], q[:n], out, np.ones((n, 3)))
    v = ts.house_v(r, ph)
    nb = r["node_voltage"][:, Network(cfg).child[0], :]
    vb = nb[:, :3] - nb[:, 3:4]
    fw = np.stack([np.real(vb * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1).reshape(n, 9) / 1e3
    res = {k: np.zeros(9) for k in ("lo0", "lo1", "hi0", "hi1")}
    if stopped == 2:          # all three phases of the feeder as regressors: the neutral couples them
        res["loC"] = np.zeros((9, 3)); res["hiC"] = np.zeros((9, 3))
        for g in range(9):
            a_ = ph[grp == g][0]
            X = np.column_stack([np.ones(n)] + [fw[:, 3 * (g // 3) + j] for j in range(3)])
            for kind, y in (("lo", v[:, grp == g].min(axis=1) - np.abs(vb[:, a_])), ("hi", v[:, grp == g].max(axis=1) - np.abs(vb[:, a_]))):
                c = np.linalg.lstsq(X, y, rcond=None)[0]
                e = y - X @ c
                res[kind + "0"][g] = c[0] + (e.min() - ENV_MARGIN if kind == "lo" else e.max() + ENV_MARGIN)
                res[kind + "C"][g] = c[1:]
        return res
    for g in range(9):
        a_ = ph[grp == g][0]
        x = fw[:, g]
        for kind, y in (("lo", v[:, grp == g].min(axis=1) - np.abs(vb[:, a_])), ("hi", v[:, grp == g].max(axis=1) - np.abs(vb[:, a_]))):
            c1, c0 = np.polyfit(x, y, 1)
            e = y - (c0 + c1 * x)
            res[kind + "0"][g] = c0 + (e.min() - ENV_MARGIN if kind == "lo" else e.max() + ENV_MARGIN)
            res[kind + "1"][g] = c1
    return res


def chunked(cfg, p, q, pv, ph, **kw):
    keys = ["house_voltage_RMS", "pv_actual_W", "phase_loading", "transformer_VA", "loss_W", "grid_W"]
    out = {x: [] for x in keys}; st = {"phase_capacity_ok": [], "transformer_ok": []}; ks = []
    for s in range(0, len(p), CHUNK):
        sl = slice(s, s + CHUNK)
        r, used, k = control(cfg, p[sl], q[sl], pv[sl], ph, **kw)
        for x in keys:
            out[x].append(r[x])
        for x in st:
            st[x].append(r["status"][x])
        ks.append(k)
    out = {x: np.concatenate(out[x]) for x in keys}
    out["status"] = {x: np.concatenate(st[x]) for x in st}
    return out, np.concatenate(ks)


def key(r):
    return (r["net"], r["ctrl"], r["design"], r["K"], r["margin"], r["pf"], r["kw"], r["year"], r["adopt"], r["seed"], r.get("fix", 0),
            r.get("learn", 0), r.get("noise", 0.0), r.get("rho", -1.0), r.get("headexact", 0), r.get("guard", "band"), r.get("mv", 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--ctrl", default="reg_l1t", choices=list(RNG))
    ap.add_argument("--design", default="S", choices=["S", "L", "V"])
    ap.add_argument("--fix", type=int, default=0, choices=[0, 1], help="1 adds the influence rule and the group current bound")
    ap.add_argument("--learn", type=int, default=0, help="commissioning days used to learn S (0 = S from the plant)")
    ap.add_argument("--noise", type=float, default=0.0, help="voltage reading noise in the learning data, volts")
    ap.add_argument("--learnv", type=int, default=1, choices=[1, 2],
                    help="2: learn_s2.py (18 November 2026): the table AND the feeder-phase map learned, the map used by the control")
    ap.add_argument("--rho", type=float, default=-1.0, help="section estimate with this load share (0-1), -1 = group bound")
    ap.add_argument("--headexact", type=int, default=0, choices=[0, 1])
    ap.add_argument("--guard", default="band", choices=["band", "pred"])
    ap.add_argument("--K", nargs="+", type=int, default=[9])
    ap.add_argument("--margins", nargs="+", type=float, default=[0.5])
    ap.add_argument("--kws", nargs="+", type=float, default=[8, 16])
    ap.add_argument("--pf", type=float, default=1.0)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--adopt", type=float, default=1.0, help="share of homes with PV")
    ap.add_argument("--mv", type=float, default=1.0, help="11 kV factor on the 433 V source (0.95, 1.05 for the sensitivity)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--Sfile", default="", help="use this learned table (.npy) instead of learning it (learn_real.py)")
    ap.add_argument("--silent", type=float, default=0.0, help="share of home devices that never report (random, seed 99)")
    ap.add_argument("--silentgrp", type=int, default=-1, help="feeder-phase group whose home devices never report")
    ap.add_argument("--estimate", type=int, default=1, help="1: reference home and learned table, 2: group bounds, 0: group upper bound only")
    ap.add_argument("--fallback", type=float, default=0.0, help="static limit of a silent home's inverter, share of its rating")
    ap.add_argument("--vwlocal", type=float, default=0.0, help="start of every inverter's own Volt-Watt curve (3 V wide), 0 = none")
    ap.add_argument("--quietstuck", type=int, default=1)
    ap.add_argument("--gballow", type=float, default=1.0, help="allowance for a silent home below the lowest reporting home, V")
    ap.add_argument("--envstop", type=int, default=0, help="1: dark feeder-phase envelopes of load only (inverters stopped)")
    ap.add_argument("--envmargin", type=float, default=0.5)
    ap.add_argument("--out")
    a = ap.parse_args()
    global QUIET_STUCK, ENV_MARGIN, GB_ALLOW
    QUIET_STUCK, ENV_MARGIN, GB_ALLOW = bool(a.quietstuck), a.envmargin, a.gballow
    out = Path(a.out) if a.out else HERE / "results" / "lite" / f"lite_{a.net}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {key(json.loads(l)) for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}.json"
    ex.STATE["tan"] = float(np.tan(np.arccos(a.pf))) if 0 < a.pf < 1 else 0.0
    for kw, seed in [(x, y) for x in a.kws for y in a.seeds]:
        cfg = ts.load_network(kw); cfg["source_line_V"] = ex.V433 * a.mv
        p, q, pv_all, dur, ph, _ = ts.year_inputs(cfg, a.year, kw)
        ex.STATE["ph"] = ph
        feeder, heads, grp = feeder_groups(cfg, ph)
        pv = pv_all
        if a.adopt < 1:
            has = np.zeros(70, bool)
            has[np.random.default_rng(seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
            pv = pv_all * has[None, :]
        S, rec = (sensitivity(cfg, p, q, pv, ph) if a.fix else None), {}
        if a.fix and a.Sfile:
            import learn_s
            S0 = S
            S = np.load(a.Sfile)
            rec = {"Sfile": Path(a.Sfile).stem, **{"learn_" + x: round(y, 4) for x, y in learn_s.errors(S, S0).items()}}
        elif a.fix and a.learn and a.learnv == 2:
            import learn_s
            import learn_s2
            S0 = S
            S, g_learned, rec = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, a.learn, a.noise, kc=0.93 if RNG[a.ctrl] else 1.0,
                                                 seed=seed, variant="all")
            rec.update({"learnv": 2, **{"learn_" + x: round(y, 4) for x, y in learn_s.errors(S, S0).items()}})
            grp, feeder = g_learned, g_learned // 3              # the control uses the learned map, not the network model
        elif a.fix and a.learn:
            import learn_s
            S0 = S
            S, rec = learn_s.learned(cfg, p, q, pv, ph, grp, heads, a.learn, a.noise, kc=0.93 if RNG[a.ctrl] else 1.0, seed=seed)
            rec.update({"learn_" + x: round(y, 4) for x, y in learn_s.errors(S, S0).items()})
        est = None
        for K in a.K:
            metered = np.arange(70) if a.design == "V" else pick_metered(cfg, p, q, pv_all, ph, grp, K)
            if a.silent > 0 or a.silentgrp >= 0:
                global UNSEEN_ALLOW
                UNSEEN_ALLOW = 1.0
                quiet = np.zeros(70, bool)
                if a.silent > 0:
                    quiet[np.random.default_rng(99).choice(70, int(round(70 * a.silent)), replace=False)] = True
                if a.silentgrp >= 0:
                    quiet |= grp == a.silentgrp
                metered = np.flatnonzero(~quiet)
                rec = {**rec, "silent_share": round(float(quiet.mean()), 3), "silent_group": a.silentgrp}
                est = silent_estimator(cfg, p, q, pv, ph, grp, S, quiet) if a.estimate == 1 else (
                    {"mode": "group", "lin": group_envelopes(cfg, p, q, pv, ph, grp, heads, stopped=int(a.envstop))} if a.estimate == 2 else None)
                rec["silent_estimate"] = int(a.estimate)
                rec["gballow"], rec["envstop"] = a.gballow, a.envstop
                if a.fallback != 0:         # a silent device renews no limit: after 3 min its inverter falls back to its static limit (R4)
                    fb = static_share(cfg, ph) if a.fallback < 0 else np.full(70, a.fallback * kw * 1000.0)
                    pv = np.where(quiet[None], np.minimum(pv, fb[None]), pv)
                    rec["silent_fallback"] = a.fallback
            for margin in a.margins:
                row = {"net": a.net, "ctrl": a.ctrl, "design": a.design, "K": K, "margin": margin, "pf": a.pf, "kw": kw,
                       "year": a.year, "adopt": a.adopt, "seed": seed, "fix": a.fix, "learn": a.learn, "noise": a.noise, "rho": a.rho, "headexact": a.headexact, "guard": a.guard, "mv": a.mv, **rec}
                if key(row) in have:
                    continue
                t0 = time.time()
                r, k = chunked(cfg, p, q, pv, ph, grp=grp, feeder=feeder, heads=heads, metered=metered,
                               report=a.design == "L", rng=RNG[a.ctrl], margin=margin, S=S, rho=a.rho if a.rho >= 0 else None,
                               headexact=bool(a.headexact), guard=a.guard, sest=est,
                               vwlocal=(a.vwlocal, a.vwlocal + 3.0) if a.vwlocal > 0 else None)
                m = ts.metrics(r, pv, None, dur, ph)
                e_av = (pv * dur[:, None]).sum(axis=0)
                on = e_av > 0
                over = ts.house_v(r, ph) > ts.VMAX + 1e-8
                row["ov_house_h_without_pv"] = float((over[:, ~on] * dur[:, None]).sum())
                row["ov_house_h_with_pv"] = float((over[:, on] * dur[:, None]).sum())
                cut = 100 * (1 - (r["pv_actual_W"] * dur[:, None]).sum(axis=0)[on] / e_av[on])
                row.update({x: m[x] for x in ("vmax_V", "vmin_V", "ov_community_h", "ov_house_h", "ov_homes_ever", "uv_community_h",
                                              "phase_overload_h", "transformer_overload_h", "max_phase_loading",
                                              "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct", "loss_MWh")})
                row.update({"ok": m["ov_community_h"] == 0 and m["uv_community_h"] == 0 and m["phase_overload_h"] == 0
                            and m["transformer_overload_h"] == 0,
                            "home_curtailed_pct_min": round(float(cut.min()), 2), "home_curtailed_pct_max": round(float(cut.max()), 2),
                            "k_min": float(k.min()), "k_max": float(k.max()), "runtime_s": round(time.time() - t0, 1)})
                print(json.dumps({x: row[x] for x in ("net", "ctrl", "design", "K", "fix", "learn", "noise", "rho", "margin", "pf", "kw", "adopt", "seed", "ok",
                                                      "ov_community_h", "uv_community_h", "phase_overload_h", "vmax_V", "vmin_V",
                                                      "pv_delivered_MWh", "curtailed_pct", "runtime_s")}), flush=True)
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
