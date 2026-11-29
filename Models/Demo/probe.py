"""The commissioning week, shown one day at a time (two-phase demonstration, 18 November 2026).

The probing of the final design (Design_433V/learn_s2.py, variant all) acted out on the twin, once a simulated minute:
  pattern   every 15 minutes each PV inverter is switched on or off at random (probability 0.5), the same pattern for
            the 15 minutes, as in the study (one step per 15-minute reading)
  amplitude the on-state is the largest share of the available output (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1,
            0.05, 0) that keeps every home of the feeder within 216-252 V and the feeder head and the transformer
            below 98 % of their ratings, chosen per feeder, and lowered further
            where the feeders together leave the band (the controller sees every home's voltage, as in the study).
            The demonstration is a day of the commissioning week after the first two, so the feeders are those of
            the map learned in the first two days.
  regulator keeps working during the commissioning (Package B), with the steps and the rules of the network-adaptive
            controller (l2.L2Adaptive.regulator), from the voltages of the previous minute
Probing commands are checked against the band by trial power flows before they are sent, so they do not pass the
export-limit rules of safety.py (which would hold the on-off steps back).
"""
from __future__ import annotations

import numpy as np

from l2 import STEPS, UP, LO, HOLD_UPDATES, HEADS, ts

CAP = 0.98                                         # head and transformer loading kept below this while probing

BASES = (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.0)


class Probe:
    name = "commissioning: probing"

    def __init__(self, twin, feeder_of, seed=1):
        self.tw = twin
        self.feeder_of = feeder_of                       # learned feeder (0-2) of every home
        self.seed = seed
        self.held = np.zeros(3, int)
        self.slot = None
        self.on = np.ones(70, bool)
        self.base = np.ones(3)

    def pattern(self, minute):
        slot = minute // 15
        if slot != self.slot:
            rng = np.random.default_rng(1000 * self.seed + 7 * self.tw.day + slot)
            self.on = rng.random(70) >= 0.5
            self.slot = slot
        return self.on

    def regulator(self, v, k):
        """l2.L2Adaptive.regulator: the lower limit first, a step towards ratio 1 after 15 minutes of headroom."""
        out = k.copy()
        for a in range(3):
            m = self.tw.ph == a
            hi = (ts.VMAX - UP) / (v[m].max() / k[a]); lo = (ts.VMIN + LO) / (v[m].min() / k[a])
            feas = (STEPS <= hi + 1e-9) & (STEPS >= lo - 1e-9)
            cur = int(np.argmin(np.abs(STEPS - k[a])))
            if not feas.any():
                ok = np.flatnonzero(STEPS >= lo - 1e-9)
                out[a] = STEPS[int(ok.min()) if len(ok) else len(STEPS) - 1]; self.held[a] = 0
                continue
            near = int(np.where(feas, np.abs(STEPS - 1), np.inf).argmin())
            if STEPS[cur] < lo - 1e-9:
                out[a] = STEPS[int(np.flatnonzero(feas).min())]; self.held[a] = 0
            elif STEPS[cur] > hi + 1e-9:
                out[a] = STEPS[int(np.flatnonzero(feas).max())]; self.held[a] = 0
            elif near != cur:
                self.held[a] += 1
                if self.held[a] >= HOLD_UPDATES:
                    out[a] = STEPS[cur + (1 if near > cur else -1)]; self.held[a] = 0
            else:
                self.held[a] = 0
        return out

    def _trial(self, fracs, k):
        """Home voltages for several candidate output fractions (rows) at this minute, one batched power flow."""
        tw = self.tw
        n = len(fracs)
        pv_av = tw.pv_available()
        p = np.zeros((n, 70, 3)); q = np.zeros((n, 70, 3))
        p[:, np.arange(70), tw.ph] = tw.P[tw.t]; q[:, np.arange(70), tw.ph] = tw.Q[tw.t]
        r = ts.run(tw.cfg, p, q, pv_av[None, :] * fracs, np.repeat(k[None, :], n, 0))
        self.load = r["phase_loading"]                      # (n, edges, 3) for the head and transformer check
        self.tx = r["transformer_VA"] / tw.tx_va
        return ts.house_v(r, tw.ph)

    def command(self, v_prev, k):
        """Regulator ratio and export limits (W) for this minute."""
        tw = self.tw
        k_new = self.regulator(v_prev, k) if v_prev is not None else k.copy()
        on = self.pattern(tw.t) & tw.has
        for _ in range(2):                                     # regulator and amplitude settled together
            caps = self._amplitude(on, k_new)
            v = self._trial((caps / np.maximum(tw.pv_available(), 1.0))[None, :], k_new)[0]
            if (v >= ts.VMIN + 1e-6).all():
                break
            k_new = self.regulator(v, k_new)                   # a low home: the regulator steps up at once
        return k_new, caps

    def _amplitude(self, on, k_new):
        tw = self.tw
        uni = np.array([b * on for b in BASES], float)
        V = self._trial(uni, k_new)
        inb = (V <= ts.VMAX + 1e-6) & (V >= ts.VMIN - 1e-6)
        lvl = np.zeros(3, int)
        self.why = ["", "", ""]
        for f in range(3):
            m = self.feeder_of == f
            ok_v = inb[:, m].all(axis=1)
            ok_h = self.load[:, HEADS[f], :].max(axis=1) <= CAP
            ok_t = (self.load[:, 0, :].max(axis=1) <= CAP) & (self.tx <= CAP)
            ok = np.flatnonzero(ok_v & ok_h & ok_t)
            lvl[f] = int(ok.min()) if len(ok) else len(BASES) - 1
            if lvl[f] > 0:                                # what stopped the next higher amplitude
                j = lvl[f] - 1
                self.why[f] = "voltage band" if not ok_v[j] else "feeder head" if not ok_h[j] else "transformer"
        for _ in range(3 * len(BASES)):
            frac = np.array(BASES)[lvl][self.feeder_of] * on
            v = self._trial(frac[None, :], k_new)[0]
            bad = (v > ts.VMAX + 1e-6) | (v < ts.VMIN - 1e-6)
            hot = [f for f in range(3) if self.load[0, HEADS[f], :].max() > CAP]
            if self.tx[0] > CAP or self.load[0, 0, :].max() > CAP:   # transformer, total or one phase: every feeder
                hot = [0, 1, 2]
            if (not bad.any() and not hot) or (lvl == len(BASES) - 1).all():
                break
            hit = np.unique(np.r_[self.feeder_of[bad], hot]).astype(int)
            lvl[hit] = np.minimum(lvl[hit] + 1, len(BASES) - 1)
            if (lvl[hit] == len(BASES) - 1).all():          # a feeder at zero still out: lower every feeder
                lvl = np.minimum(lvl + 1, len(BASES) - 1)
        self.base = np.array(BASES)[lvl]
        self.n_on = int(on.sum())
        caps = np.where(on, self.base[self.feeder_of] * tw.pv_available(), 0.0)
        return np.where(tw.has, caps, tw.rating_w)
