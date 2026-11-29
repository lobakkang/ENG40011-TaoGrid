"""Digital twin of a 70-home community for the TaoGrid demonstration (HD revision, 14 November 2026).

The twin is the 'field': network B1 (weak feeders, Package B) or B2 (strong feeders) at the 433 V base
(Models/Baselines/networks/<net>_433.json), solved with the project power flow every simulated minute. Loads and PV
come from the 2025 15-minute inputs, interpolated to one minute. By default PV sits on a random half of the homes
(the uneven-uptake case of test T54, seed 1), 16 kWp each, the same total as 8 kWp on every home.
Events change the field, not the controller:
  cloud      PV of one feeder drops to a fraction for some minutes, then returns at once (a cloud edge)
  silence    home devices stop reporting (random share, or a whole feeder phase)
The regulator and the inverters act only on commands that have passed the safety arbitration (safety.py).
Each inverter keeps its own Volt-Watt: above 253 V it reduces output within the minute and recovers slowly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "Tier1_Validation"
NETS = HERE.parent / "Baselines" / "networks"
sys.path.insert(0, str(T1)); sys.path.insert(0, str(T1 / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402

YEAR = 2025


class Twin:
    def __init__(self, kw=16.0, net="B1", uneven=True, seed=1, day=None):
        self.kw, self.net, self.uneven = kw, net, uneven
        ts.NETWORK = NETS / f"{net}_433.json"
        self.cfg = ts.load_network(kw)
        p, q, pv, dur, ph, times = ts.year_inputs(self.cfg, YEAR, kw)
        self.has = np.ones(70, bool)
        if uneven:
            self.has[:] = False
            self.has[np.random.default_rng(seed).choice(70, 35, replace=False)] = True
        pv = pv * self.has[None, :]
        self.year = (p, q, pv, ph)                          # kept for the commissioning week (server.commission)
        wx = np.load(T1 / "inputs" / f"hybrid_{YEAR}_15min.npz")
        self.ph = ph
        self.feeder = np.array([h["feeder"] for h in self.cfg["houses"]])
        self.tap = np.array([h["tap"] for h in self.cfg["houses"]])
        self.rating_w = kw * 1000.0
        self.tx_va = float(self.cfg["transformer"]["rating_VA"])
        if day is None:  # clearest day of the year by default
            day = int(np.argmax(pv[:, self.has].sum(axis=1).reshape(-1, 96).sum(axis=1)))
        self.day = day
        self.date = str(times[day * 96])[:10]
        sl = slice(day * 96, day * 96 + 97)
        P, Q, PV = p[sl], q[sl], pv[sl]
        if len(P) < 97:
            P, Q, PV = np.vstack([P, P[-1:]]), np.vstack([Q, Q[-1:]]), np.vstack([PV, PV[-1:]])
        x15, x1 = np.arange(97) * 15, np.arange(1440)
        self.P = np.stack([np.interp(x1, x15, P[:, h, ph[h]]) for h in range(70)], axis=1)
        self.Q = np.stack([np.interp(x1, x15, Q[:, h, ph[h]]) for h in range(70)], axis=1)
        self.PV = np.stack([np.interp(x1, x15, PV[:, h]) for h in range(70)], axis=1)
        g15 = np.r_[wx["ghi_Wm2"][day * 96: day * 96 + 96], wx["ghi_Wm2"][min(day * 96 + 96, len(wx["ghi_Wm2"]) - 1)]]
        a15 = np.r_[wx["air_C"][day * 96: day * 96 + 96], wx["air_C"][min(day * 96 + 96, len(wx["air_C"]) - 1)]]
        self.GHI = np.interp(x1, x15, g15)        # NASA POWER global horizontal irradiance, W/m2
        self.AIR = np.interp(x1, x15, a15)        # air temperature, C
        self.reset()

    def reset(self, minute=360):
        self.t = minute
        self.k = np.ones(3)
        self.cap = np.full(70, self.rating_w)       # export limits in force at the inverters (W)
        self.local = np.ones(70)                    # inverter Volt-Watt factor
        self.cloud = {}                             # feeder -> (until minute, fraction)
        self.silent = np.zeros(70, bool)
        self.meter_fault = np.zeros(70)             # V added to a home's reported voltage (faulty meter)
        self.last = None

    def pv_available(self):
        pv = self.PV[self.t].copy()
        for f, (until, frac) in list(self.cloud.items()):
            if self.t < until:
                pv[self.feeder == f] *= frac
            else:
                del self.cloud[f]
        return pv

    def solve(self, k=None, cap=None, local=None):
        k = self.k if k is None else k
        cap = self.cap if cap is None else cap
        local = self.local if local is None else local
        pv_av = self.pv_available()
        pv_out = np.minimum(pv_av, cap) * local
        p = np.zeros((1, 70, 3)); q = np.zeros((1, 70, 3))
        p[0, np.arange(70), self.ph] = self.P[self.t]; q[0, np.arange(70), self.ph] = self.Q[self.t]
        r = ts.run(self.cfg, p, q, pv_out[None, :], k[None, :])
        return r, pv_av, pv_out

    def step(self):
        """Advance one minute: solve, apply the inverters' Volt-Watt, report what the field looks like."""
        r, pv_av, pv_out = self.solve()
        v = ts.house_v(r, self.ph)[0]
        for _ in range(2):                          # inverter Volt-Watt within the minute, 253-259 V
            hot = (v > 253.0) & self.has
            if not hot.any():
                break
            self.local[hot] = np.maximum(self.local[hot] - 0.1 * self.rating_w / np.maximum(pv_av[hot], 1.0), 0.0)
            r, pv_av, pv_out = self.solve()
            v = ts.house_v(r, self.ph)[0]
        self.local = np.minimum(self.local + 0.02, 1.0)   # slow recovery
        vb = r["node_voltage"][0, 1, :3] - r["node_voltage"][0, 1, 3]
        i = r["edge_current"][0]
        S = np.array([vb * np.conj(i[e, :3]) for e in (1, 25, 48)])   # feeder-head power per phase, measured at the station
        load = float(r["phase_loading"][0].max())
        tx = float(r["transformer_VA"][0] / self.tx_va)
        shade = np.ones(70)
        for f, (until, frac) in self.cloud.items():
            shade[self.feeder == f] = frac
        self.last = {"ghi": float(self.GHI[self.t] * shade.mean()), "ghi_clear": float(self.GHI[self.t]),
                     "air": float(self.AIR[self.t]), "t": self.t, "v": v, "vbus": np.abs(vb), "S": S, "pv_av": pv_av, "pv_out": pv_out,
                     "loading": load, "edge_loading": r["phase_loading"][0], "tx": tx, "k": self.k.copy(),
                     "load_w": self.P[self.t].copy()}
        self.t = (self.t + 1) % 1440
        return self.last

    def measurements(self, rng):
        """What home devices report: voltage with +/-0.3 V meter noise, NaN when silent."""
        v = self.last["v"] + rng.uniform(-0.3, 0.3, 70) + self.meter_fault
        return np.where(self.silent, np.nan, v)
