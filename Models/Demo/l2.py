"""L2 station coordinator for the route-3 demonstration (software in the loop).

Every update (60 s of simulated time) L2:
  1. reads the L1 reports (house voltages, NaN for homes that do not report) and the station measurements
  2. estimates the voltages of silent homes with the trained estimator (AI_Models/vest, MLP v2), or with
     feeder interpolation if the model cannot be loaded, and adds a 1 V allowance to estimated values
  3. proposes a regulator step per phase: +/-10 % in 2.5 % steps, 1 V upper and 1.5 V lower allowance,
     fast down / slow up (a higher step only for the lower limit or after 15 min of headroom)
  4. proposes export limits (L1t): homes downstream of a section above 98 % of its rating, and homes within
     1 V of 252 V, are cut in proportion to the excess. Limits are relaxed by 5 % of the rating per update
     where the whole path has headroom
Proposals go to the safety arbitration (safety.py) before anything reaches the field.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "Tier1_Validation"
VEST = HERE.parent / "AI_Models" / "vest"
sys.path.insert(0, str(T1)); sys.path.insert(0, str(T1 / "benchmark" / "steady" / "python")); sys.path.insert(0, str(VEST))
import tier1_study as ts  # noqa: E402
from powerflow import Network  # noqa: E402

STEPS = 1 + 0.025 * np.arange(-4, 5)
UP, LO = 1.0, 1.5
HOLD_UPDATES = 15
LINE_CAP = 0.98     # network-adaptive controller: head and transformer target, as the design. Once a minute the step up of the
                    # limits is checked against it (predicted head current) and a regulator step down is allowed for
V0 = 240.0


class Estimator:
    def __init__(self, ph, feeder, tap):
        self.ph, self.feeder, self.tap = ph, feeder, tap
        self.kind = "interpolation"
        try:
            import torch
            from train_vest import MLP
            self.torch = torch
            sd = torch.load(VEST / "reports" / "vest_mlp_v2.pt", map_location="cpu")
            n_in = sd["net.0.weight"].shape[1]
            self.net = MLP(n_in); self.net.load_state_dict(sd); self.net.eval()
            self.kind = "neural network (vest MLP v2)"
        except Exception as e:                                   # noqa: BLE001
            self.net = None
            self.err = str(e)

    def __call__(self, v, vbus, S, k, kw):
        mask = np.isfinite(v)
        if mask.all():
            return v.copy(), mask
        if self.net is not None:
            st = np.concatenate([(vbus - V0) / 10, (k - 1) * 10, S.real.reshape(9) / 5e4, S.imag.reshape(9) / 5e4,
                                 [kw / 10]]).astype(np.float32)
            vn = np.where(mask, (np.nan_to_num(v) - V0) / 10, 0.0)
            x = np.concatenate([st, vn, mask.astype(np.float32)]).astype(np.float32)[None, :]
            with self.torch.no_grad():
                est = self.net(self.torch.tensor(x)).numpy()[0] * 10 + V0
        else:
            est = np.empty(70)
            for f in (1, 2, 3):
                for a in range(3):
                    g = np.flatnonzero((self.feeder == f) & (self.ph == a))
                    rep = g[mask[g]]
                    xs = np.r_[0, self.tap[rep]]; ys = np.r_[vbus[a], v[rep]]
                    o = np.argsort(xs)
                    est[g] = np.interp(self.tap[g], xs[o], ys[o])
        return np.where(mask, v, est), mask

    def loo(self, v, vbus, S, k, kw):
        """Each reporting home's voltage estimated as if that home were silent (one batch of 70)."""
        if self.net is None:
            return None
        mask = np.isfinite(v)
        st = np.concatenate([(vbus - V0) / 10, (k - 1) * 10, S.real.reshape(9) / 5e4, S.imag.reshape(9) / 5e4,
                             [kw / 10]]).astype(np.float32)
        vn = np.where(mask, (np.nan_to_num(v) - V0) / 10, 0.0).astype(np.float32)
        X = np.repeat(np.concatenate([st, vn, mask.astype(np.float32)])[None, :], 70, axis=0)
        for i in range(70):
            X[i, 25 + i] = 0.0; X[i, 95 + i] = 0.0
        with self.torch.no_grad():
            out = self.net(self.torch.tensor(X)).numpy()
        return out[np.arange(70), np.arange(70)] * 10 + V0


class MeterCheck:
    """L1 data validation (study: AI_Models/vest/anomaly_detection.py). Every 15 min: residual = reported minus the
    leave-one-out estimate. When the operating state differs from the estimator's training data (for example the
    demo's simplified export limits at midday) the residual of healthy end-of-feeder meters can drift by several
    volts, but slowly. A meter fault is a step. So each home keeps a slow baseline of its residual (about 2 h) and
    a two-sided CUSUM runs on the departure from that baseline in units of 0.5 V (k = 1, h = 12). The baseline stops
    following a home while its statistic is building up. One home is flagged per check (the largest statistic),
    then the others restart because the biasing input is gone."""
    SIGMA, K, H, SKIP, ALPHA = 0.5, 1.0, 12.0, 4, 0.5

    def __init__(self, ph=None):
        self.ph = ph; self.n = 0; self.base = None
        self.sp = np.zeros(70); self.sn = np.zeros(70); self.flagged = np.zeros(70, bool)

    def update(self, v, est, loo_fn=None):
        r = np.nan_to_num(v - est)
        self.n += 1
        if self.n <= self.SKIP:
            self.base = r.copy()
            return []
        d = r - self.base
        if self.ph is not None:                  # remove what the whole phase does together (tap steps, limits)
            ok = np.isfinite(v) & ~self.flagged
            for a in range(3):
                m = (self.ph == a)
                if (m & ok).sum() >= 3:
                    d[m] = d[m] - np.median(d[m & ok])
        z = d / self.SIGMA
        self.sp = np.maximum(0, self.sp + z - self.K); self.sn = np.maximum(0, self.sn - z - self.K)
        quiet = np.maximum(self.sp, self.sn) < self.H / 3
        self.base = np.where(quiet, self.base + self.ALPHA * (r - self.base), self.base)
        stat = np.where(self.flagged | ~np.isfinite(v), 0.0, np.maximum(self.sp, self.sn))
        if stat.max() <= self.H:
            return []
        i = int(np.argmax(stat))
        self.flagged[i] = True
        self.sp[:] = 0; self.sn[:] = 0
        return [(i, float(d[i]))]


class L2:
    def __init__(self, twin):
        self.tw = twin
        self.net = Network(twin.cfg)
        self.sub = ts.downstream_mask(self.net)                  # (edges, 70)
        self.rating = self.net.phase_rating
        self.est = Estimator(twin.ph, twin.feeder, twin.tap)
        self.held = np.zeros(3, int)
        self.caps = np.full(70, twin.rating_w)
        self.check = MeterCheck(twin.ph); self.updates = 0; self.flag_events = []

    def regulator(self, vfull, estimated, k):
        hi_v = np.where(estimated, vfull + 1.0, vfull)
        lo_v = np.where(estimated, vfull - 1.0, vfull)
        out, why = k.copy(), []
        for a in range(3):
            m = self.tw.ph == a
            hi = (ts.VMAX - UP) / (hi_v[m].max() / k[a]); lo = (ts.VMIN + LO) / (lo_v[m].min() / k[a])
            feas = (STEPS <= hi + 1e-9) & (STEPS >= lo - 1e-9)
            cur = int(np.argmin(np.abs(STEPS - k[a])))
            if not feas.any():
                tgt = int(np.flatnonzero(STEPS <= hi).max()) if (STEPS <= hi).any() else 0
                out[a] = STEPS[tgt]; self.held[a] = 0; why.append(f"{'ABC'[a]}: band too narrow, protect 252 V")
                continue
            near = int(np.where(feas, np.abs(STEPS - 1), np.inf).argmin())
            if STEPS[cur] > hi + 1e-9:                          # protective move, at once
                tgt = int(np.flatnonzero(feas).max())
                out[a] = STEPS[tgt]; self.held[a] = 0; why.append(f"{'ABC'[a]}: step down for the upper limit")
            elif STEPS[cur] < lo - 1e-9:                        # protective move, at once
                tgt = int(np.flatnonzero(feas).min())
                out[a] = STEPS[tgt]; self.held[a] = 0; why.append(f"{'ABC'[a]}: step up for the lower limit")
            elif near != cur:                                   # relaxing move towards 1, only after 15 min
                self.held[a] += 1
                if self.held[a] >= HOLD_UPDATES:
                    nxt = cur + (1 if near > cur else -1)
                    out[a] = STEPS[nxt]; self.held[a] = 0
                    why.append(f"{'ABC'[a]}: headroom held 15 min, one step towards ratio 1")
            else:
                self.held[a] = 0
        return out, why

    def limits(self, vfull, loading):
        caps = self.caps.copy()
        rating = self.tw.rating_w
        over = np.clip(loading.max(axis=1) - 0.98, 0, None)       # per edge, worst phase
        cut = np.zeros(70)
        for e in np.flatnonzero(over > 0):
            cut[self.sub[e]] = np.maximum(cut[self.sub[e]], over[e] / 0.98)
        hot = vfull > ts.VMAX - UP
        cut[hot] = np.maximum(cut[hot], 0.10)
        pv = self.tw.last["pv_out"]
        tightened = cut > 0
        caps[tightened] = np.minimum(caps[tightened], pv[tightened] * (1 - 1.5 * cut[tightened]))
        head = loading.max(axis=1) < 0.93
        free = ~tightened & ~(vfull > ts.VMAX - UP - 1.0) & np.array([head[self.sub[:, h]].all() for h in range(70)])
        caps[free] = np.minimum(caps[free] + 0.05 * rating, rating)
        return np.clip(caps, 0, rating), int(tightened.sum())

    def update(self, meas, vbus, S, k, loading):
        self.flag_events = []
        meas = np.where(self.check.flagged, np.nan, meas)      # flagged meters are treated as silent
        if self.updates % 15 == 0:
            loo = self.est.loo(meas, vbus, S, k, self.tw.kw)
            if loo is not None:
                kw = self.tw.kw
                self.flag_events = self.check.update(meas, loo, lambda m: self.est.loo(m, vbus, S, k, kw))
                if self.flag_events:
                    meas = np.where(self.check.flagged, np.nan, meas)
        self.updates += 1
        vfull, mask = self.est(meas, vbus, S, k, self.tw.kw)
        k_new, why = self.regulator(vfull, ~mask, k)
        caps, n_cut = self.limits(vfull, loading)
        self.caps = caps
        return {"k": k_new, "caps": caps, "why": why, "estimated": ~mask, "v_est": vfull, "n_cut": n_cut,
                "flags": self.flag_events, "flagged": self.check.flagged.copy()}


# ------------------------------------------------------------------------------------ HD revision, 14 November 2026
HEADS = (1, 25, 48)


class L2First(L2):
    """The first TaoGrid controller as tested in T54: a home is curtailed only when its own voltage is near 252 V, and
    conductors are watched at the transformer and the feeder heads (the station's own measurements)."""
    name = "first controller"

    def update(self, meas, vbus, S, k, loading):
        """As L2.update without the leave-one-out meter check: the trained estimator it relies on was trained at the
        earlier 415 V base with every home on PV, and at 433 V with uneven uptake it flags healthy meters."""
        self.flag_events = []
        self.updates += 1
        vfull, mask = self.est(meas, vbus, S, k, self.tw.kw)
        k_new, why = self.regulator(vfull, ~mask, k)
        caps, n_cut = self.limits(vfull, loading)
        self.caps = caps
        return {"k": k_new, "caps": caps, "why": why, "estimated": ~mask, "v_est": vfull, "n_cut": n_cut,
                "flags": [], "flagged": np.zeros(70, bool)}

    def limits(self, vfull, loading):
        caps = self.caps.copy()
        rating = self.tw.rating_w
        cut = np.zeros(70)
        for e in (0,) + HEADS:
            over = max(float(loading[e].max()) - 0.98, 0.0)
            if over > 0:
                cut[self.sub[e]] = np.maximum(cut[self.sub[e]], over / 0.98)
        hot = vfull > ts.VMAX - UP
        cut[hot] = np.maximum(cut[hot], 0.10)
        pv = self.tw.last["pv_out"]
        tightened = cut > 0
        caps[tightened] = np.minimum(caps[tightened], pv[tightened] * (1 - 1.5 * cut[tightened]))
        ok = max(float(loading[e].max()) for e in (0,) + HEADS) < 0.93
        free = ~tightened & ~(vfull > ts.VMAX - UP - 1.0) & ok
        caps[free] = np.minimum(caps[free] + 0.05 * rating, rating)
        return np.clip(caps, 0, rating), int(tightened.sum())


class L2Adaptive(L2):
    """The network-adaptive controller (Section 3.3 of the report, lite.py --fix 1 --rho 0 --headexact 1 --guard pred)
    acting by feedback once a minute. It needs the sensitivity table S learned at commissioning. It sees the voltage
    and the inverter output of every home and the station's own measurements (bus voltage, feeder-head and
    transformer loading), and uses no network model: the order of the homes along each feeder phase comes from S."""
    name = "network-adaptive"

    def __init__(self, twin, S, grp=None):
        super().__init__(twin)
        self.S = S
        self.Spos = np.clip(S, 0.0, None)
        d = np.where(np.diag(S) > 0, np.diag(S), np.inf)
        self.infl = (S >= 0.1 * d[None, :]) | np.eye(70, dtype=bool)
        ph, feeder = twin.ph, twin.feeder
        # feeder-phase groups: the map learned at commissioning (learn_s2.py) when given, else from the network model
        self.grp = (feeder - 1) * 3 + ph if grp is None else np.asarray(grp)
        has = np.abs(S).max(axis=0) > 0
        pos = np.zeros(70)
        for g in range(9):
            js = np.flatnonzero((self.grp == g) & has)
            for i in np.flatnonzero(self.grp == g):
                o = js[js != i]
                pos[i] = S[i, o].max() if len(o) else 0.0
        self.cut_home = np.flatnonzero(has)
        self.down = (self.grp[None, :] == self.grp[self.cut_home][:, None]) & (pos[None, :] >= pos[self.cut_home][:, None] - 1e-12)
        self.down[np.arange(len(self.cut_home)), self.cut_home] = True
        self.whole = self.down.sum(axis=1) == np.bincount(self.grp, minlength=9)[self.grp[self.cut_home]]
        self.fdr = self.grp // 3 + 1                             # feeder 1-3 of every home, learned or from the model
        self.rating_head = np.array([self.rating[HEADS[f - 1]] for f in self.fdr])
        self.frac = np.ones(70)

    def regulator(self, v_hi, v_lo, k):
        """Same steps and timing as the first controller, but the lower limit comes first when both cannot be met:
        export limits can remove an overvoltage, only the regulator can raise a low voltage. v_hi and v_lo are the
        upper and lower bounds of every home's voltage (equal for reporting homes)."""
        out, why = k.copy(), []
        for a in range(3):
            m = self.tw.ph == a
            hi = (ts.VMAX - UP) / (v_hi[m].max() / k[a]); lo = (ts.VMIN + LO) / (v_lo[m].min() / k[a])
            feas = (STEPS <= hi + 1e-9) & (STEPS >= lo - 1e-9)
            cur = int(np.argmin(np.abs(STEPS - k[a])))
            if not feas.any():
                ok = np.flatnonzero(STEPS >= lo - 1e-9)
                tgt = int(ok.min()) if len(ok) else len(STEPS) - 1
                if tgt != cur:
                    why.append(f"{'ABC'[a]}: protect 216 V, export limits take care of 252 V")
                out[a] = STEPS[tgt]; self.held[a] = 0
                continue
            near = int(np.where(feas, np.abs(STEPS - 1), np.inf).argmin())
            if STEPS[cur] < lo - 1e-9:
                out[a] = STEPS[int(np.flatnonzero(feas).min())]; self.held[a] = 0
                why.append(f"{'ABC'[a]}: step up for the lower limit")
            elif STEPS[cur] > hi + 1e-9:
                out[a] = STEPS[int(np.flatnonzero(feas).max())]; self.held[a] = 0
                why.append(f"{'ABC'[a]}: step down for the upper limit")
            elif near != cur:
                self.held[a] += 1
                if self.held[a] >= HOLD_UPDATES:
                    out[a] = STEPS[cur + (1 if near > cur else -1)]; self.held[a] = 0
                    why.append(f"{'ABC'[a]}: headroom held 15 min, one step towards ratio 1")
            else:
                self.held[a] = 0
        return out, why

    def limits(self, vfull, loading):
        tw = self.tw
        pv_av, pv_out = tw.last["pv_av"], tw.last["pv_out"]
        rating = tw.rating_w
        vctl = ts.VMAX - UP
        f = np.where(pv_av > 1.0, np.clip(pv_out / np.maximum(pv_av, 1.0), 0, 1), 1.0)
        # section estimate: measured head, inverter output of the homes beyond every other section
        i_h = pv_out / np.maximum(vfull, 1.0)
        est = self.down.astype(float) @ i_h
        ratio = est / (self.rating_head[self.cut_home] * LINE_CAP)
        head_meas = np.array([float(loading[HEADS[self.fdr[h] - 1]][self.grp[h] % 3]) / LINE_CAP for h in self.cut_home])
        ratio = np.where(self.whole, head_meas, ratio)
        worst = np.where(self.down, ratio[:, None], 0.0).max(axis=0)
        worst = np.maximum(worst, float(loading[0].max()) / LINE_CAP)
        cut_v = np.where(vfull > vctl, np.clip(1 - (vfull - vctl) / 8.0, 0.7, 0.98), 1.0)
        cut_t = np.where(worst > 1.0, np.clip(1 - 1.2 * (worst - 1.0) / worst, 0.7, 0.99), 1.0)
        # a home above the limit that cannot help itself is brought back by the PV homes that raise it
        stuck = (vfull > vctl) & ((pv_av <= 1.0) | (f < 0.02))
        e = np.where(stuck, vfull - vctl, 0.0)
        avail = (pv_out > 1.0).astype(float)
        den = (self.Spos ** 2) @ avail
        w = np.divide(e, den, out=np.zeros_like(e), where=den > 0)
        d_w = (w @ self.Spos) * avail
        cut_x = np.clip(1 - 1.2 * d_w / np.maximum(pv_out, 1.0), 0.5, 1.0)
        cut = np.minimum(np.minimum(cut_v, cut_t), cut_x)
        room = (pv_av > 1.0) & (f < 1) & (vfull < vctl - 1.5) & (worst < 0.97) & (cut >= 1)
        step_w = 0.05 * pv_av * room
        rise = self.Spos @ step_w
        hot = vfull + rise > vctl - 0.2
        room &= ~(hot[:, None] & (self.Spos * step_w[None, :] > 0.1 * rise[:, None])).any(axis=0)
        # the step up must also keep the feeder head within its target: the added current of every feeder phase is
        # predicted, and the step of that group scaled down where it would carry the head past the target
        inc = 0.05 * room.astype(float)
        hl = np.array([float(loading[HEADS[self.fdr[h] - 1]][self.grp[h] % 3]) for h in range(70)])
        for g in range(9):
            m = (self.grp == g) & room
            if not m.any():
                continue
            add = float((0.05 * pv_av[m] / np.maximum(vfull[m], 1.0)).sum()) / float(self.rating_head[np.flatnonzero(self.grp == g)[0]])
            if add > 0:
                inc[m] *= float(np.clip((LINE_CAP - hl[m][0]) / add, 0.0, 1.0))
        # and the transformer, phase by phase (edge 0: the transformer's secondary, one current per phase)
        for a in range(3):
            m = (self.grp % 3 == a) & room
            if not m.any():
                continue
            add = float((inc[m] * pv_av[m] / np.maximum(vfull[m], 1.0)).sum()) / float(self.rating[0])
            if add > 0:
                inc[m] *= float(np.clip((LINE_CAP - float(loading[0][a])) / add, 0.0, 1.0))
        new = np.where(cut < 1, f * cut, np.where(room, np.minimum(1.0, f + inc), f))
        caps = np.where(pv_av > 1.0, new * pv_av, rating)
        # the limit is lifted entirely only well below the control voltage: a home near it keeps a limit that follows its
        # output, so a fast morning ramp of the available PV cannot carry it past 252 V between two updates
        caps = np.where((new >= 0.999) & (vfull < vctl - 3.0), rating, caps)
        # what binds this minute, for the decision feed of the demonstration page
        lim = (pv_av > 1.0) & (np.minimum(caps, pv_av) < 0.995 * pv_av)
        frac_lim = float(np.mean(np.minimum(caps, pv_av)[lim] / pv_av[lim])) if lim.any() else 1.0
        tx_ph = int(np.argmax(loading[0])); tx_l = float(loading[0][tx_ph])
        heads = [(float(loading[HEADS[f]].max()), f + 1, int(np.argmax(loading[HEADS[f]]))) for f in range(3)]
        hl_max, hf, hp = max(heads)
        hot_h = int(np.argmax(vfull))
        if (cut_t < 1).any() or (worst > 0.97).any():
            if tx_l >= hl_max:
                why = f"transformer {'ABC'[tx_ph]} {100 * tx_l:.0f} %"
            else:
                why = f"feeder {hf} head {'ABC'[hp]} {100 * hl_max:.0f} %"
            kind = "thermal"
        elif (cut_x < 1).any():
            why = f"home F{self.fdr[hot_h]}-{'ABC'[self.grp[hot_h] % 3]} {vfull[hot_h]:.1f} V via its neighbours"
            kind = "neighbours"
        elif (cut_v < 1).any() or lim.any():
            why = f"home F{self.fdr[hot_h]}-{'ABC'[self.grp[hot_h] % 3]} {vfull[hot_h]:.1f} V"
            kind = "voltage"
        else:
            why, kind = "no limit binds", "free"
        self.info = {"kind": kind, "why": why, "n_limited": int(lim.sum()), "mean_limit": frac_lim,
                     "n_voltage": int((cut_v < 1).sum()), "n_thermal": int((cut_t < 1).sum()), "n_neighbours": int((cut_x < 1).sum())}
        return np.clip(caps, 0, rating), int((cut < 1).sum())

    def update(self, meas, vbus, S, k, loading):
        # silent homes get two bounds with a 1 V allowance: for the upper limit the highest reporting home of their
        # feeder phase (or their own last report if the whole feeder phase is silent), for the lower limit the
        # lowest reporting home of the feeder phase (or their own last report). Last reports are kept per unit ratio.
        seen_now = np.isfinite(meas)
        kh = np.asarray(k, float)[self.tw.ph]
        if not hasattr(self, "last_pu"):
            self.last_pu = np.full(70, np.nan)
        self.last_pu[seen_now] = meas[seen_now] / kh[seen_now]
        v_hi, v_lo = meas.copy(), meas.copy()
        for g in range(9):
            m = self.grp == g
            seen, miss = m & seen_now, m & ~seen_now
            if not miss.any():
                continue
            if seen.any():
                v_hi[miss] = np.nanmax(meas[seen]) + 1.0; v_lo[miss] = np.nanmin(meas[seen]) - 1.0
            else:
                v_hi[miss] = self.last_pu[miss] * kh[miss] + 1.0; v_lo[miss] = self.last_pu[miss] * kh[miss] - 1.0
        never = ~np.isfinite(v_hi)
        if never.any():
            v_hi[never] = np.nanmax(v_hi) + 1.0; v_lo[never] = np.nanmin(v_lo) - 1.0
        v = v_hi
        self.updates += 1
        k_new, why = self.regulator(v_hi, v_lo, k)
        # the limits are set for the voltages the new regulator step will give, so a step up for 216 V
        # does not push a home without PV above 252 V for a minute
        v_next = v * (np.asarray(k_new, float) / np.asarray(k, float))[self.tw.ph]
        # and for the currents of that step: a step down raises the current of the same power
        load_next = np.asarray(loading) * (np.asarray(k, float) / np.asarray(k_new, float))[None, :]
        caps, n_cut = self.limits(v_next, load_next)
        caps[~seen_now] = np.minimum(caps[~seen_now], self.caps[~seen_now])   # a silent home's limit is never raised
        self.caps = caps
        return {"k": k_new, "caps": caps, "why": why, "estimated": ~np.isfinite(meas), "v_est": v, "n_cut": n_cut,
                "flags": [], "flagged": np.zeros(70, bool)}
