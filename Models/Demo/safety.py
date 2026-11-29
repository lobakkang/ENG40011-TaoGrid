"""Deterministic safety arbitration between L2 and the field (test protocol T27: permission, expiry, logging,
rollback). No L2 or AI output reaches the regulator or an inverter without passing these rules.

  R1 range        regulator ratio on the step grid within +/-10 %, export limit within 0 and the inverter rating
  R2 rate         at most one regulator step per phase per update, except a step down (always allowed)
  R3 data age     if more than half of the homes are silent, regulator steps up are blocked and export limits may
                  only tighten (the estimate is not trusted for relaxing anything)
  R4 expiry       every export limit carries an expiry (3 min). If L2 stops renewing it, each L1 falls back to its
                  local default of 50 % of the rating. The regulator holds its last step and keeps its own bypass
  R5 rollback     if a step up is followed by a home below 216 V or above 252 V that was not there before, the
                  previous step is restored at the next update
Every decision is logged with time, rule and outcome.
"""
from __future__ import annotations

import numpy as np

STEPS = 1 + 0.025 * np.arange(-4, 5)
EXPIRY_MIN = 3
FALLBACK = 0.5


class Safety:
    def __init__(self, rating_w):
        self.rating = rating_w
        self.log = []
        self.expiry = None
        self.prev = None          # (k before the last step up, violations before)

    def note(self, t, rule, msg, outcome):
        self.log.append({"t": int(t), "rule": rule, "msg": msg, "outcome": outcome})
        self.log = self.log[-200:]

    def check(self, t, cmd, k_now, caps_now, silent_share, violations):
        k = np.array(cmd["k"], float)
        caps = np.array(cmd["caps"], float)
        # R5 rollback of the last step up
        if self.prev is not None:
            k_before, v_before = self.prev
            if violations > v_before:
                self.note(t, "R5", f"violations {v_before} -> {violations} after a step up, previous step restored", "rollback")
                k = k_before.copy()
            self.prev = None
        # R1 range and grid
        snapped = STEPS[np.abs(k[:, None] - STEPS[None, :]).argmin(axis=1)]
        if np.any(np.abs(snapped - k) > 1e-9):
            self.note(t, "R1", "ratio off the step grid, snapped", "modified")
        k = snapped
        if np.any(caps < 0) or np.any(caps > self.rating):
            self.note(t, "R1", "export limit outside 0-rating, clipped", "modified")
        caps = np.clip(caps, 0, self.rating)
        # R2 rate
        for a in range(3):
            d = int(round((k[a] - k_now[a]) / 0.025))
            if d > 1:
                k[a] = k_now[a] + 0.025
                self.note(t, "R2", f"phase {'ABC'[a]}: {d} steps up requested, limited to one", "modified")
        # R3 data age
        if silent_share > 0.5:
            if np.any(k > k_now + 1e-9):
                self.note(t, "R3", f"{silent_share:.0%} of homes silent: step up blocked", "rejected")
                k = np.minimum(k, k_now)
            caps = np.minimum(caps, caps_now)
        if np.any(k > k_now + 1e-9):
            self.prev = (np.array(k_now, float), violations)
        changed = np.flatnonzero(np.abs(k - k_now) > 1e-9)
        for a in changed:
            self.note(t, "OK", f"phase {'ABC'[a]}: ratio {k_now[a]:.3f} -> {k[a]:.3f}", "approved")
        self.expiry = t + EXPIRY_MIN
        return k, caps

    def field_caps(self, t, caps):
        """Export limits actually in force at the inverters: expired limits fall back to the local default."""
        if self.expiry is not None and t > self.expiry:
            if not getattr(self, "_expired", False):
                self.note(t, "R4", "export limits expired (no L2 renewal), L1 fallback to 50 % of rating", "fallback")
                self._expired = True
            return np.minimum(caps, FALLBACK * self.rating)
        self._expired = False
        return caps
