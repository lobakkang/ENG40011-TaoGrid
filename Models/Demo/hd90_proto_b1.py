"""Real-time prototype on B1 Package B with PV on half the homes, causal throughout (report request, 28 November 2026).

The demonstration's twin (twin.py: project power flow every simulated minute, 2025 loads and Kuching PV interpolated to
one minute) on network B1 (--net B2: the strong network) at 433 V, Package B (series regulator), 16 kWp on a random half of the homes (--every 1: every home) (seed 1, the same
35 homes as lite.py --adopt 0.5 --seeds 1), the clearest day of 2025 for those homes (--day variable: the day whose 15-minute PV changes, summed, are largest against twice its peak, among days with at
least 30 % of the best day's energy, so a broken-cloud day; cloudy: the least PV energy), 07:00-19:00. Changes from the
recorded demonstration (server.py), all to remove knowledge a real controller does not have:
  inverter Volt-Watt  the design's curve, 100 % at 251.5 V and 0 % at 254.5 V on the inverter's own terminal voltage,
                      a static curve settled within the minute (no memory between minutes), instead of the twin's 253-259 V
                      with slow recovery
  table and map       learned by the causal commissioning week of Design_433V/hd90_causal_probing_vw.py on this twin's
                      network and homes (7 days, one-minute decisions from the previous minute's readings, Volt-Watt,
                      margin m, reading noise, load look-back hist), not by learn_s2.py (whose probing chooses each step
                      from that step's own voltages). --table study keeps the learn_s2.py table for comparison
  phase 1 probing     a day of the commissioning week acted out minute by minute with the causal rule: the share of each
                      learned feeder is chosen from the previous minute's readings (home voltages with noise, reported
                      inverter outputs, regulator ratio, feeder-head and transformer loading measured at the station),
                      predicted with the learned rise per kW of feeder output, and kept to 216 + m to 252 - m V with a
                      regulator ratio within its range and the heads and transformer at or below 98 %. The demonstration's
                      probe.py chose the share by trial power flows of the current minute, which needs a network model.
                      The on/off pattern, its 15-minute slots and the regulator rule are probe.py's. A share is a share of
                      the inverter's own available output (an inverter-side setting)
                      (hd90_proto_b1_minviol.py is a tested variant that keeps the least-violation share instead of 0 and
                      predicts each home's own on/off change: fewer undervoltage minutes in a 7-day test, but more
                      overload minutes over 14 days, since neither version checks mid-feeder sections; not used)
                      Remedies for the undervoltage at pattern switches (off by default, hd90_proto_week.py --prereg 1
                      --ramp R): (a) in the last minute of each 15-minute slot the regulator moves one 2.5 % step up on a
                      phase whose lowest home is within m + 4 V of 216 V, if the highest home still has room for it at
                      252 - m (at most one step, only before a switch); (b) the inverters that change state at a switch
                      ramp over R minutes instead of switching at once
                      --safe (hd90_proto_week.py, hd90_proto_b1.py): the probing commands pass safety.py (range, one regulator
                      step up per update, rollback, renewal), the heads and the transformer are kept at or below 90 % while
                      probing, and from the day the map exists the learned controller's section estimate (rho = 0) bounds
                      every section at 90 % of the feeder conductor rating
  phase 2 learned     l2.L2Adaptive with the learned table and map, through safety.py, once a minute, as server.py, timed
Reported per phase: minutes with any home outside 216-252 V, minutes with any conductor or the transformer over its
rating, PV delivered and available (kWh), highest and lowest voltage, PV removed by the inverters' Volt-Watt, and for
phase 2 the L2 computing time per one-minute decision (this laptop, Python).

Usage: python hd90_proto_b1.py --hist 1 --noise 0.5 --margin 1 [--table causal|study] --out x.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Design_433V"))
import twin as twinmod  # noqa: E402
import l2 as l2mod  # noqa: E402
import safety as safemod  # noqa: E402
import probe as probemod  # noqa: E402
import learn_s  # noqa: E402
import learn_s2  # noqa: E402
import lite  # noqa: E402
from sparse import feeder_groups  # noqa: E402
import hd90_causal_probing_vw as V  # noqa: E402
from hd90_causal_probing import feasible, BASES, NB, K_INIT, K_MIN, K_MAX, DP_MIN  # noqa: E402

ts = twinmod.ts
VW1, VW2 = 251.5, 254.5
START, END = 7 * 60, 19 * 60
CAP = 0.98


class TwinVW(twinmod.Twin):
    """twin.Twin with the design's inverter Volt-Watt curve (251.5-254.5 V)."""

    def step(self):
        self.local = np.ones(70)                    # static curve, settled within the minute (no memory)
        r, pv_av, pv_out = self.solve()
        v = ts.house_v(r, self.ph)[0]
        for _ in range(8):
            tgt = np.clip((VW2 - v) / (VW2 - VW1), 0.0, 1.0)
            new = np.where(self.has, np.minimum(self.local, tgt), 1.0)
            if np.max(np.abs(new - self.local)) < 1e-3:
                break
            self.local = 0.5 * self.local + 0.5 * new if _ > 3 else new
            r, pv_av, pv_out = self.solve()
            v = ts.house_v(r, self.ph)[0]
        self.vw_cut_w = float((np.minimum(pv_av, self.cap) * (1.0 - self.local)).sum())
        vb = r["node_voltage"][0, 1, :3] - r["node_voltage"][0, 1, 3]
        i = r["edge_current"][0]
        S = np.array([vb * np.conj(i[e, :3]) for e in (1, 25, 48)])
        self.last = {"t": self.t, "v": v, "vbus": np.abs(vb), "S": S, "pv_av": pv_av, "pv_out": pv_out,
                     "loading": float(r["phase_loading"][0].max()), "edge_loading": r["phase_loading"][0],
                     "tx": float(r["transformer_VA"][0] / self.tx_va), "k": self.k.copy(), "load_w": self.P[self.t].copy()}
        self.t = (self.t + 1) % 1440
        return self.last


class CausalProbe(probemod.Probe):
    def __init__(self, tw, feeder_of, margin, hist, noise, rng):
        super().__init__(tw, feeder_of)
        self.margin, self.hist, self.noise, self.rng = margin, hist, noise, rng
        self.lvl = np.full(3, NB - 1)
        self.kv = np.full(3, K_INIT)
        self.prev = [None] * 3
        self.past = []
        rating = l2mod.Network(tw.cfg).phase_rating
        self.head_w = np.array([rating[h] * 230.0 for h in l2mod.HEADS])     # W per phase at each feeder head
        self.groups = [np.flatnonzero(feeder_of == f) for f in range(3)]
        self.active = [f for f in range(3) if len(self.groups[f])]
        self.single = len(self.active) == 1                  # before the map: one group, every head checked with it
        self.prereg, self.ramp, self.drop_V = False, 0, 4.0  # remedies (hd90_proto_week.py --prereg, --ramp)
        self.old_on = None
        self.cap = CAP                                       # head and transformer loading limit while probing (--safe: 0.90)
        self.sec = None                                      # section estimate from a learned table (set_sections)

    def set_sections(self, S, g):
        """The learned controller's section estimate (lite.control, rho = 0, head exact): S orders the homes of each
        learned feeder phase; the section feeding PV home i carries at most the inverter current of the homes at or
        beyond it, against the feeder conductor rating times the probing limit."""
        has = np.abs(S).max(axis=0) > 0
        pos = np.zeros(70)
        for grp_ in range(9):
            js = np.flatnonzero((g == grp_) & has)
            for i in np.flatnonzero(g == grp_):
                o = js[js != i]
                pos[i] = S[i, o].max() if len(o) else 0.0
        cut = np.flatnonzero(has)
        down = (g[None, :] == g[cut][:, None]) & (pos[None, :] >= pos[cut][:, None] - 1e-12)
        down[np.arange(len(cut)), cut] = True
        rating_a = self.head_w[g[cut] // 3] / 230.0
        self.sec = (down.astype(float), rating_a)

    def command(self, last, k):
        tw = self.tw
        on_prev = self.on.copy() & tw.has
        slot0, on0 = self.slot, self.on.copy()
        on = self.pattern(tw.t) & tw.has
        if self.slot != slot0:
            self.old_on = on0 & tw.has                       # the pattern of the slot that just ended
        if last is None or last["pv_av"].sum() < 1.0:
            self.lvl[:] = NB - 1; self.prev = [None] * 3; self.past = []
            self.base = BASES[self.lvl]
            return k.copy(), np.where(tw.has, 0.0, tw.rating_w)
        vm = last["v"] + self.rng.normal(0.0, self.noise, 70)
        k_new = self.regulator(vm, k)
        om = last["pv_out"] * (1 + self.rng.normal(0.0, 0.01, 70)) / 1e3
        u = vm / k[tw.ph]
        s_now = BASES[self.lvl]
        P = np.array([om[g].sum() if len(g) else 0.0 for g in self.groups])
        avail = np.where(s_now > 0, P / np.maximum(s_now, 1e-9), np.nan)
        for f in self.active:
            g = self.groups[f]
            hi = u[g].max()
            if self.prev[f] is not None and abs(P[f] - self.prev[f][1]) >= DP_MIN:
                self.kv[f] = float(np.clip(0.5 * self.kv[f] + 0.5 * np.clip((hi - self.prev[f][0]) / (P[f] - self.prev[f][1]), K_MIN, K_MAX), K_MIN, K_MAX))
            self.prev[f] = (hi, P[f])
        fo = np.zeros(70); ko = np.zeros(70)
        for f, g in enumerate(self.groups):
            fo[g] = P[f]; ko[g] = self.kv[f]
        self.past = (self.past + [(u, fo)])[-15 * self.hist:]
        base = np.array([uu - ko * x for uu, x in self.past])
        u_hi, u_lo = base.max(axis=0) + ko * fo, base.min(axis=0) + ko * fo
        head = last["edge_loading"][list(l2mod.HEADS), :].max(axis=1)
        tx = max(last["tx"], float(last["edge_loading"][0].max()))
        if self.sec is not None:                             # each home's output at share 1 (kW) for the section estimate
            a_home = np.zeros(70)
            for f, g in enumerate(self.groups):
                if not len(g):
                    continue
                run = g[on_prev[g] & (om[g] > 0.01)]
                mean_a = (om[run] / max(s_now[f], 1e-9)).mean() if (len(run) and s_now[f] > 0) else 0.0
                a_home[g] = np.where(on_prev[g] & (s_now[f] > 0), om[g] / max(s_now[f], 1e-9), mean_a)

        def dp(levels):
            return np.array([avail[f] * BASES[levels[f]] - P[f] if (s_now[f] > 0 and f in self.active) else 0.0 for f in range(3)]) * 1e3

        def ok(levels):
            d = dp(levels)
            rise = np.zeros(70)
            for f, g in enumerate(self.groups):
                rise[g] = ko[g] * d[f] / 1e3
            if not feasible(u_hi, u_lo, rise, tw.ph, self.margin, True):
                return False
            dh = [d[self.active[0]]] * 3 if self.single else d
            if any(head[f] + max(dh[f], 0.0) / 3 / self.head_w[f] > self.cap for f in range(3)):
                return False
            if self.sec is not None:
                share = np.zeros(70)
                for f, g in enumerate(self.groups):
                    share[g] = BASES[levels[f]]
                out_a = np.where(on, share * a_home, 0.0) * 1e3 / 230.0          # A per home, next minute
                down, rating_a = self.sec
                if np.any(down @ out_a > self.cap * rating_a):
                    return False
            return tx + max(d.sum(), 0.0) / tw.tx_va <= self.cap

        new = self.lvl.copy()
        for f in self.active:
            if s_now[f] == 0:
                new[f] = NB - 2
                continue
            new[f] = NB - 1
            for i in range(NB - 1):
                trial = new.copy(); trial[f] = i
                for f2 in self.active:
                    if f2 > f:
                        trial[f2] = self.lvl[f2]
                if ok(trial):
                    new[f] = i
                    break
        for _ in range(NB):
            if ok(new) or (new[self.active] == NB - 1).all():
                break
            new = np.minimum(new + 1, NB - 1)
        self.lvl = new
        self.base = BASES[new]
        frac = on.astype(float)
        j = tw.t % 15
        if self.ramp and self.old_on is not None and j < self.ramp:      # (b) ramp the switch over `ramp` minutes
            frac = self.old_on + (on.astype(float) - self.old_on) * (j + 1) / (self.ramp + 1)
        if self.prereg and j == 14:                          # (a) the next minute switches the pattern: one step up
            steps = l2mod.STEPS                              # beforehand where the lowest home is close to 216 V and
            for a_ in range(3):                              # the highest still has room for it
                m = tw.ph == a_
                cur = int(np.argmin(np.abs(steps - k_new[a_])))
                if cur + 1 < len(steps) and u_lo[m].min() * k_new[a_] < ts.VMIN + self.margin + self.drop_V                         and u_hi[m].max() * steps[cur + 1] <= ts.VMAX - self.margin:
                    k_new[a_] = steps[cur + 1]
        caps = frac * self.base[self.feeder_of] * tw.pv_available()
        return k_new, np.where(tw.has, caps, tw.rating_w)


def score():
    return {"minutes": 0, "out_min": 0, "ol_min": 0, "ol_transformer_min": 0, "ol_head_min": 0, "ol_section_min": 0,
            "ol_max_loading": 0.0, "kWh": 0.0, "kWh_av": 0.0, "vmax": 0.0, "vmin": 999.0, "vw_removed_kWh": 0.0}


def add(sc, tw, last):
    v = last["v"]
    sc["minutes"] += 1
    sc["out_min"] += int((v > 252.0).any() or (v < 216.0).any())
    el = last["edge_loading"].max(axis=1)                      # per conductor, worst phase
    sc["ol_min"] += int(float(el.max()) > 1.0 or last["tx"] > 1.0)
    sc["ol_transformer_min"] += int(last["tx"] > 1.0 or el[0] > 1.0)             # edge 0 is the transformer
    sc["ol_head_min"] += int(bool((el[list(l2mod.HEADS)] > 1.0).any()))
    sec = np.ones(len(el), bool); sec[0] = False; sec[list(l2mod.HEADS)] = False
    sc["ol_section_min"] += int(bool((el[sec] > 1.0).any()))
    sc["ol_max_loading"] = max(sc["ol_max_loading"], float(el.max()), float(last["tx"]))
    sc["kWh"] += float(last["pv_out"].sum()) / 6e4
    sc["kWh_av"] += float(last["pv_av"].sum()) / 6e4
    sc["vw_removed_kWh"] += tw.vw_cut_w / 6e4
    sc["vmax"] = max(sc["vmax"], float(v.max())); sc["vmin"] = min(sc["vmin"], float(v.min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--table", default="causal", choices=["causal", "study"])
    ap.add_argument("--day", default="clear", choices=["clear", "variable", "cloudy"],
                    help="clear: most PV energy; variable: largest sum of 15-min changes over twice the day's peak, among days with at least 30 % of the best day's energy; cloudy: least PV energy")
    ap.add_argument("--net", default="B1", choices=["B1", "B2"])
    ap.add_argument("--every", type=int, default=0, help="1: PV on every home instead of half")
    ap.add_argument("--safe", type=int, default=0, help="1: probing through safety.py, 90 % limit, section estimate (learned table)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    UNEVEN = not a.every
    tw = TwinVW(16.0, a.net, uneven=UNEVEN, seed=1)
    if a.day != "clear":
        pvd = tw.year[2][:, tw.has].sum(axis=1).reshape(-1, 96)
        idx = np.abs(np.diff(pvd, axis=1)).sum(axis=1) / np.maximum(2 * pvd.max(axis=1), 1.0) * (pvd.sum(axis=1) > 0.3 * pvd.sum(axis=1).max()) if a.day == "variable" else np.where(pvd.sum(axis=1) > 0, pvd.sum(axis=1), np.inf)
        day = int(np.argmax(idx) if a.day == "variable" else np.argmin(idx))
        tw = TwinVW(16.0, a.net, uneven=UNEVEN, seed=1, day=day)
    p, q, pv, ph = tw.year
    lite.ex.STATE["tan"] = 0.0; lite.ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(tw.cfg, ph)
    S0 = lite.sensitivity(tw.cfg, p, q, pv, ph)
    js = pv.max(axis=0) > 0
    out = {"safe": a.safe, "net": a.net, "package": "B", "kw": 16.0, "adopt": 0.5 if UNEVEN else 1.0, "seed": 1 if UNEVEN else 0, "day_kind": a.day, "date": tw.date, "n_pv": int(tw.has.sum()),
           "hist": a.hist, "noise_V": a.noise, "margin_V": a.margin, "table": a.table, "vw_curve_V": [VW1, VW2]}
    if a.table == "causal":
        d, m = V.run_pass(tw.cfg, p, q, pv, ph, heads, 7, 0.93, 0, a.margin, a.noise, a.hist, 1, True, a.noise)
        S, g = V.fit_days(d, 7, a.noise, 0)
        out["commissioning_week"] = {k: round(float(m[x]), 3) for k, x in (("daylight_min_above_252", "ov_day"), ("daylight_min_below_216", "uv_day"),
                                                                         ("night_min_below_216", "uv_night"), ("vmax_V", "vmax"), ("pv_delivered_MWh", "pv"),
                                                                         ("pv_available_MWh", "pv_available"), ("vw_removed_MWh", "vw_cut"))}
    else:
        S, g, _ = learn_s2.learned(tw.cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93, seed=1, variant="all")
    out["table_corr"] = round(float(np.corrcoef(S[:, js].ravel(), S0[:, js].ravel())[0, 1]), 4)
    out["map_accuracy"] = round(float((g == grp).mean()), 3)
    # phase 1: probing day, causal
    rng = np.random.default_rng(0)
    tw.reset(START); tw.vw_cut_w = 0.0
    pr = CausalProbe(tw, g // 3, a.margin, a.hist, a.noise, rng)
    if a.safe:
        pr.cap = 0.90
        pr.set_sections(S, g)
        safe1 = safemod.Safety(tw.rating_w)
    last, sc = None, score()
    el_day = []
    while tw.t < END:
        if a.safe:
            k_cmd, caps_cmd = pr.command(last, tw.k)
            viol = 0 if last is None else int(((last["v"] > 252) | (last["v"] < 216)).sum())
            k_ok, caps_ok = safe1.check(tw.t, {"k": k_cmd, "caps": caps_cmd}, tw.k, tw.cap, 0.0, viol)
            tw.k, tw.cap = k_ok, safe1.field_caps(tw.t, caps_ok)
        else:
            tw.k, tw.cap = pr.command(last, tw.k)
        last = tw.step()
        add(sc, tw, last)
        el_day.append(np.r_[last["edge_loading"].max(axis=1), last["tx"]])
    el = np.array(el_day); nb = len(el) // 10
    m10 = el[:nb * 10].reshape(nb, 10, -1).mean(axis=1)
    sc["windows10"], sc["ol10_windows"], sc["ol10_max_loading"] = nb, int((m10 > 1.0).any(axis=1).sum()), float(m10.max())
    out["phase1_probing"] = {k: round(v, 2) if isinstance(v, float) else v for k, v in sc.items()}
    # phase 2: learned control, as server.py
    rng = np.random.default_rng(0)
    tw.reset(START); tw.vw_cut_w = 0.0
    safe = safemod.Safety(tw.rating_w)
    ctl = l2mod.L2Adaptive(tw, S, grp=g)
    tw.step()
    sc, dts = score(), []
    for i in range(5 + END - START):
        last = tw.step()
        meas = tw.measurements(rng)
        c0 = time.perf_counter()
        cmd = ctl.update(meas, last["vbus"], last["S"], tw.k, last["edge_loading"])
        k, caps = safe.check(last["t"], cmd, tw.k, ctl.caps, 0.0, int(((last["v"] > 252) | (last["v"] < 216)).sum()))
        dts.append(time.perf_counter() - c0)
        tw.k = k; ctl.caps = caps; tw.cap = safe.field_caps(last["t"], ctl.caps)
        if i == 4:
            kk, cp, lo = tw.k.copy(), tw.cap.copy(), tw.local.copy()
            tw.reset(START); tw.k, tw.cap, tw.local = kk, cp, lo; tw.vw_cut_w = 0.0
            tw.step()
            continue
        if i > 4:
            add(sc, tw, last)
    out["phase2_learned"] = {k: round(v, 2) if isinstance(v, float) else v for k, v in sc.items()}
    out["phase2_l2_ms_per_decision"] = {"mean": round(1e3 * float(np.mean(dts)), 1), "max": round(1e3 * float(np.max(dts)), 1)}
    out["probing_share_of_learned_pct"] = round(100 * out["phase1_probing"]["kWh"] / max(out["phase2_learned"]["kWh"], 1e-9), 1)
    out["runtime_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
