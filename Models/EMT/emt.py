"""Electromagnetic-transient (EMT) model of the TaoGrid route-3 network.

Network: the full Existing System benchmark (Models/Tier1_Validation/benchmark): ideal LV-referred 11 kV source,
400 kVA transformer branch, three feeders of 20 m four-conductor sections with mutual coupling, 70 single-phase
services and homes. Same impedances as the frozen steady-state power flow.

Method: EMTP-type nodal solution with trapezoidal companion models of every R-L branch (time step 50 us).
Neutral earthed at the LV bus only (Electricity Rules 1999, r. 34(4)). Very small leakage conductance (1 uS) at
every node keeps the nodal matrix regular when parts of the network are disconnected.

Elements
  source       per-phase EMF behind the transformer impedance; the series regulator multiplies the EMF by a
               per-phase ratio k (tap steps), bypass sets k = 1; the 4-pole island breaker removes the source
  feeder heads relay-controlled breakers (edges 1, 25, 48), each pole opens at its next current zero
  homes        constant-impedance load (from a power-flow snapshot) and a current-controlled PV inverter:
               in phase with the terminal voltage, amplitude min(P / Vrms, 1.2 x rated), IEC 61727 trip times
               and a bridge limit: the output current falls within 2 ms while the terminal voltage exceeds 2.0 x the
               nominal 230 V peak, the load-rejection envelope measured on commercial inverters (NREL/TP-5D00-63510)
  converter    Tier 3 grid-forming converter at the LV bus: virtual-synchronous swing equation, voltage PI,
               filter inductance, instantaneous current limit; synchronising controller for reclosure
  faults       phase-to-neutral resistance at any node
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "Tier1_Validation"
sys.path.insert(0, str(T1)); sys.path.insert(0, str(T1 / "benchmark" / "steady" / "python"))

F0 = 50.0
W0 = 2 * np.pi * F0
V0 = float(__import__("os").environ.get("EMT_VLL", "415")) / np.sqrt(3)   # 239.6 V (benchmark source), EMT_VLL=433 for the 433 V base
VNOM = 415.0 / np.sqrt(3)       # nominal 240 V: the island target of the grid-forming converter, whatever the base
PH = np.array([0.0, -2 * np.pi / 3, 2 * np.pi / 3])
HEADS = (1, 25, 48)


@dataclass
class Settings:
    dt: float = 50e-6
    relay_group: str = "grid"         # "grid" or "island"
    relay_grid: tuple = (280.0, 0.3)  # forward low-set pickup (A rms), definite time (s)
    relay_island: tuple = (120.0, 0.2)
    relay_hiset: float = 6500.0
    breaker_time: float = 0.04
    pv_limit_pu: float = 1.2
    pv_tau: float = 0.02              # time constant of the inverter current-amplitude reference (s)
    # Instantaneous terminal voltage above which an inverter bridge can no longer drive current into the grid
    # (x nominal 230 V peak). A full-bridge inverter cannot push current against an AC voltage above its DC link,
    # so an ideal current source over-predicts load-rejection overvoltage. 2.0 is the envelope measured on five
    # commercial inverters at load ratios up to 10: no instantaneous voltage above 200 % of nominal peak
    # (Nelson et al., 2015, NREL/TP-5D00-63510, highest 196.3 %).
    pv_vcap_pu: float = 2.0
    conv_kva: float = 150.0
    conv_ilim_pu: float = 1.5
    conv_xf_pu: float = 0.10
    conv_H: float = 2.0
    conv_droop: float = 0.01          # frequency drop at rated power, per unit


class Network:
    """Unknown-voltage indexing, branch data and nodal matrix assembly."""

    def __init__(self, cfg, dt):
        from powerflow import Network as PFNet
        self.cfg = cfg
        self.pf = PFNet(cfg)
        c = self.pf
        self.dt = dt
        self.house_phase = np.array(["ABC".index(h["phase"]) for h in cfg["houses"]])
        self.hnode = c.hnode
        n_nodes = c.edges + 1
        # active conductors per node
        active = {1: [0, 1, 2]}  # bus: neutral is the earth point
        house_of = {int(n): k for k, n in enumerate(c.hnode)}
        for n in range(2, n_nodes):
            if n in house_of:
                active[n] = [int(self.house_phase[house_of[n]]), 3]
            else:
                active[n] = [0, 1, 2, 3]
        self.idx = {}
        k = 0
        for n in range(1, n_nodes):
            for cc in active[n]:
                self.idx[(n, cc)] = k; k += 1
        self.N = k
        self.GND = k  # extended vector slot fixed at 0 V
        def ix(n, cc):
            return self.idx.get((n, cc), self.GND)
        self.ix = ix
        # branches (edges 1..)
        self.br = []
        for e in range(1, c.edges):
            p, ch = int(c.parent[e]), int(c.child[e])
            conds = active[ch] if ch in house_of else [0, 1, 2, 3]
            R = c.R[e][np.ix_(conds, conds)]
            L = c.X[e][np.ix_(conds, conds)] / W0
            A = R + 2 * L / dt
            G = np.linalg.inv(A)
            B = 2 * L / dt - R
            self.br.append({"e": e, "conds": conds, "G": G, "B": B,
                            "pi": np.array([ix(p, cc) for cc in conds]), "ci": np.array([ix(ch, cc) for cc in conds]),
                            "open": np.zeros(len(conds), bool)})
        # source / transformer branch (edge 0): per phase R, L
        self.Rs = np.real(c.Z[0][0, 0]); self.Ls = np.imag(c.Z[0][0, 0]) / W0
        self.Gs = 1.0 / (self.Rs + 2 * self.Ls / dt); self.Bs = 2 * self.Ls / dt - self.Rs
        self.bus = np.array([ix(1, a) for a in range(3)])
        # house terminal indices
        self.hp = np.array([ix(int(n), int(self.house_phase[k])) for k, n in enumerate(c.hnode)])
        self.hn = np.array([ix(int(n), 3) for n in c.hnode])


class Sim:
    def __init__(self, net: Network, s: Settings, zload, ipv_set, pv_avail_W, pv_rated_A, k_reg):
        self.net, self.s = net, s
        self.dt = s.dt
        self.t = 0.0
        self.zload = zload                  # complex load impedance per home (phase-to-neutral)
        self.pv_avail = pv_avail_W.astype(float)
        self.pv_rated = pv_rated_A
        self.k = np.array(k_reg, float)      # regulator ratio per phase
        self.source_on = True
        self.grid_phase = 0.0
        self.faults = []                    # (node, phase, R)
        self.conv_on = False
        # load companion (series R-L) per home
        R = zload.real; L = np.maximum(zload.imag, 0) / W0
        self.lG = 1 / (R + 2 * L / self.dt); self.lB = 2 * L / self.dt - R
        self.il = np.zeros(70); self.vl = np.zeros(70)
        # PV state
        self.pv_on = np.ones(70, bool) & (self.pv_avail > 0)
        self.pv_fixed = ipv_set              # None for dynamic control, or fixed rms current (validation)
        self.pv_timer = np.zeros(70)
        self.ipv = np.zeros(70)
        self.irms_f = np.zeros(70)
        self.pv_gate = np.ones(70)
        self.pv_clamped = False      # set once any inverter reaches the bridge voltage limit
        self.pv_vgate = np.ones(70)  # current scale of the bridge voltage limit
        # branch states
        for b in net.br:
            b["i"] = np.zeros(len(b["conds"])); b["v"] = np.zeros(len(b["conds"]))
        self.is_ = np.zeros(3); self.vs = np.zeros(3)
        # converter
        cb = s.conv_kva * 1e3 / 3 / V0
        self.conv_irated = cb
        zb = V0 / cb
        self.Lf = s.conv_xf_pu * zb / W0; self.Rf = 0.01 * zb
        self.Gf = 1 / (self.Rf + 2 * self.Lf / self.dt); self.Bf = 2 * self.Lf / self.dt - self.Rf
        self.ic = np.zeros(3); self.vc = np.zeros(3)
        self.theta = 0.0; self.omega = W0; self.omega_set = W0
        self.E = np.sqrt(2) * V0 * np.ones(3); self.vint = np.zeros(3); self.pf_meas = 0.0
        self.conv_kref = np.full(3, VNOM / V0)          # island target 240 V (1 on the 415 V base)
        # rings for one-cycle rms
        self.nwin = int(round(1 / F0 / self.dt))
        self.ring = {}
        self.V = np.zeros(net.N + 1)
        # relays and feeder breakers
        self.relay_timer = np.zeros(3); self.relay_trip_t = np.full(3, np.inf); self.relay_tripped = np.zeros(3, bool)
        self.fb = {e: next(b for b in net.br if b["e"] == e) for e in HEADS}
        # PLL on the bus
        self.pll_th = 0.0; self.pll_w = W0; self.pll_int = 0.0
        self.log = []
        self.events = []
        self.hooks = []
        self.factor()

    # ---------- helpers
    def rms(self, key, x):
        """One-cycle running rms of the array x (instantaneous values)."""
        r = self.ring.get(key)
        x = np.asarray(x, float)
        if r is None:
            r = {"buf": np.zeros((self.nwin,) + x.shape), "pos": 0, "sum": np.zeros(x.shape), "n": 0}
            self.ring[key] = r
        old = r["buf"][r["pos"]]
        r["sum"] += x * x - old * old
        r["buf"][r["pos"]] = x
        r["pos"] = (r["pos"] + 1) % self.nwin
        r["n"] = min(r["n"] + 1, self.nwin)
        return np.sqrt(np.maximum(r["sum"], 0) / max(r["n"], 1))

    def dft(self, key, x, t):
        """One-cycle sliding DFT at 50 Hz: rms phasor X with x(t) = sqrt(2) Im(X exp(j w t))."""
        r = self.ring.get(key)
        c = np.asarray(x, float) * np.exp(-1j * W0 * t)
        if r is None:
            r = {"buf": np.zeros((self.nwin,) + c.shape, complex), "pos": 0, "sum": np.zeros(c.shape, complex), "n": 0}
            self.ring[key] = r
        r["sum"] += c - r["buf"][r["pos"]]
        r["buf"][r["pos"]] = c
        r["pos"] = (r["pos"] + 1) % self.nwin
        r["n"] = min(r["n"] + 1, self.nwin)
        return 1j * np.sqrt(2) * r["sum"] / self.nwin

    def mean(self, key, x):
        r = self.ring.get(key)
        x = np.asarray(x, float)
        if r is None:
            r = {"buf": np.zeros((self.nwin,) + x.shape), "pos": 0, "sum": np.zeros(x.shape), "n": 0}
            self.ring[key] = r
        r["sum"] += x - r["buf"][r["pos"]]
        r["buf"][r["pos"]] = x
        r["pos"] = (r["pos"] + 1) % self.nwin
        r["n"] = min(r["n"] + 1, self.nwin)
        return r["sum"] / max(r["n"], 1)

    # ---------- start from the steady-state phasors of a power-flow solution
    def init_phasors(self, v_nodes, i_edges):
        """v_nodes (nodes, 4), i_edges (edges, 4): rms phasors with the source as V0*k*exp(j*PH).
        Time convention x(t) = sqrt(2) Im(X exp(j w t)), so x(0) = sqrt(2) Im(X)."""
        net = self.net
        f = lambda X: np.sqrt(2) * np.imag(X)
        V = np.zeros(net.N + 1)
        for (n, cc), k in net.idx.items():
            V[k] = f(v_nodes[n, cc])
        self.V = V
        for b in net.br:
            e = b["e"]; conds = b["conds"]
            b["i"] = f(i_edges[e, conds])
            b["v"] = V[b["pi"]] - V[b["ci"]]
        vh = V[net.hp] - V[net.hn]
        vph = np.array([v_nodes[int(n), int(net.house_phase[k])] - v_nodes[int(n), 3] for k, n in enumerate(net.hnode)])
        self.vl = vh; self.il = f(vph / self.zload)
        self.is_ = f(i_edges[0, :3]); self.vs = np.sqrt(2) * V0 * self.k * np.sin(PH) - V[net.bus]
        # fill the one-cycle rms windows with the steady-state waveforms ending at t = 0
        ts_ = -np.arange(self.nwin - 1, -1, -1) * self.dt
        rot = np.exp(1j * W0 * ts_)[:, None]
        buf = np.sqrt(2) * np.imag(vph[None, :] * rot)
        self.ring["vhouse"] = {"buf": buf.copy(), "pos": 0, "sum": (buf ** 2).sum(0), "n": self.nwin}
        vbph = v_nodes[1, :3]
        bb = np.sqrt(2) * np.imag(vbph[None, :] * rot)
        self.ring["vbus_conv"] = {"buf": bb.copy(), "pos": 0, "sum": (bb ** 2).sum(0), "n": self.nwin}
        for j, e in enumerate(HEADS):
            ib = np.sqrt(2) * np.imag(i_edges[e, :3][None, :] * rot)
            self.ring[f"irel{j}"] = {"buf": ib.copy(), "pos": 0, "sum": (ib ** 2).sum(0), "n": self.nwin}
            pb = bb * ib
            self.ring[f"prel{j}"] = {"buf": pb.copy(), "pos": 0, "sum": pb.sum(0), "n": self.nwin}
        cb = buf * np.exp(-1j * W0 * ts_)[:, None]
        self.ring["vh"] = {"buf": cb.copy(), "pos": 0, "sum": cb.sum(0), "n": self.nwin}
        if self.pv_fixed is not None:
            irms = np.where(self.pv_on, self.pv_fixed, 0.0)
        else:
            irms = np.where(self.pv_on, np.minimum(self.pv_avail / np.abs(vph), self.s.pv_limit_pu * self.pv_rated), 0.0)
        self.irms_f = irms.copy()
        self.ipv = np.sqrt(2) * np.imag(irms * vph / np.abs(vph))

    # ---------- nodal matrix
    def factor(self):
        net = self.net
        N = net.N
        Y = np.eye(N + 1) * 1e-6
        for b in net.br:
            m = ~b["open"]
            if not m.any():
                continue
            G = b["G"].copy()
            if (~m).any():  # some poles open: rebuild companion for the closed conductors only
                sel = np.flatnonzero(m)
                e = b["e"]; conds = [b["conds"][j] for j in sel]
                R = net.pf.R[e][np.ix_(conds, conds)]; L = net.pf.X[e][np.ix_(conds, conds)] / W0
                Gs = np.linalg.inv(R + 2 * L / self.dt)
                b["Gp"], b["Bp"], b["sel"] = Gs, 2 * L / self.dt - R, sel
                G = np.zeros_like(G); G[np.ix_(sel, sel)] = Gs
            else:
                b["sel"] = None
            pi, ci = b["pi"], b["ci"]
            Y[np.ix_(pi, pi)] += G; Y[np.ix_(ci, ci)] += G
            Y[np.ix_(pi, ci)] -= G; Y[np.ix_(ci, pi)] -= G
        hp, hn = net.hp, net.hn
        for k in range(70):
            g = self.lG[k]
            Y[hp[k], hp[k]] += g; Y[hn[k], hn[k]] += g; Y[hp[k], hn[k]] -= g; Y[hn[k], hp[k]] -= g
        if self.source_on:
            for a in range(3):
                Y[net.bus[a], net.bus[a]] += net.Gs
        if self.conv_on:
            for a in range(3):
                Y[net.bus[a], net.bus[a]] += self.Gf
        for (node, ph, R) in self.faults:
            p, n = net.ix(node, ph), net.ix(node, 3)
            g = 1 / R
            Y[p, p] += g; Y[n, n] += g; Y[p, n] -= g; Y[n, p] -= g
        Y = Y[:N, :N]
        self.lu = lu_factor(Y)

    # ---------- one time step
    def step(self):
        net, dt = self.net, self.dt
        t = self.t + dt
        N = net.N
        J = np.zeros(N + 1)
        V = self.V
        # branch histories
        for b in net.br:
            if b["open"].all():
                b["h"] = None; continue
            if b["sel"] is None:
                h = b["G"] @ (b["v"] + b["B"] @ b["i"])
            else:
                sel = b["sel"]; h = np.zeros(len(b["conds"]))
                h[sel] = b["Gp"] @ (b["v"][sel] + b["Bp"] @ b["i"][sel])
            b["h"] = h
            np.add.at(J, b["pi"], -h); np.add.at(J, b["ci"], h)
        # loads
        hl = self.lG * (self.vl + self.lB * self.il)
        np.add.at(J, net.hp, -hl); np.add.at(J, net.hn, hl)
        # PV inverters: current-controlled, reference angle from the terminal-voltage fundamental phasor
        # (one-cycle sliding DFT, i.e. a synchronisation loop of about 20 ms); amplitude min(P / |V|, limit)
        vpn = V[net.hp] - V[net.hn]
        self.rms("vhouse", vpn)
        ph_ = self.dft("vh", vpn, self.t)                  # rms fundamental phasor, sin convention
        vr = np.abs(ph_)
        self.vh_fund = vr
        if self.pv_fixed is not None:
            irms = np.where(self.pv_on, self.pv_fixed, 0.0)
        else:
            target = np.where(self.pv_on & (vr > 12.0), np.minimum(self.pv_avail / np.maximum(vr, 1.0),
                                                                    self.s.pv_limit_pu * self.pv_rated), 0.0)
            # current-amplitude reference follows the DC-link power balance with a first-order lag
            self.irms_f = np.where(self.pv_on, self.irms_f + (target - self.irms_f) * dt / self.s.pv_tau, self.irms_f)
            # a tripped inverter's output current decays to zero over 2 ms (output filter), not in one step
            self.pv_gate = np.where(self.pv_on, 1.0, np.maximum(self.pv_gate - dt / 0.002, 0.0))
            irms = self.irms_f * self.pv_gate
        unit = np.where(vr > 1.0, ph_ / np.maximum(vr, 1.0), 0.0)
        self.ipv = np.sqrt(2) * np.imag(irms * unit * np.exp(1j * W0 * t))
        # bridge limit: while the terminal voltage is beyond the DC-link envelope the bridge loses current control,
        # so the output current falls within 2 ms (the output filter, as for a trip) and recovers over one cycle.
        # A step to zero in one time step would chop the current in the line inductances.
        vcap = self.s.pv_vcap_pu * np.sqrt(2) * 230.0
        over = np.abs(vpn) > vcap
        self.pv_vgate = np.where(over, np.maximum(self.pv_vgate - dt / 0.002, 0.0), np.minimum(self.pv_vgate + dt / 0.02, 1.0))
        if over.any():
            self.pv_clamped = True
        self.ipv = self.ipv * self.pv_vgate
        np.add.at(J, net.hp, self.ipv); np.add.at(J, net.hn, -self.ipv)
        # source
        e = np.sqrt(2) * V0 * self.k * np.sin(W0 * t + self.grid_phase + PH)
        if self.source_on:
            hs = net.Gs * (self.vs + net.Bs * self.is_)
            J[net.bus] += net.Gs * e + hs
        # grid-forming converter
        if self.conv_on:
            ec = self.conv_emf(t)
            hc = self.Gf * (self.vc + self.Bf * self.ic)
            # instantaneous current limit: choose the emf so the predicted current stays within the limit
            vb_prev = V[net.bus]
            ipred = self.Gf * (ec - vb_prev) + hc
            ilim = np.sqrt(2) * self.s.conv_ilim_pu * self.conv_irated
            lim = np.abs(ipred) > ilim
            self.conv_limiting = bool(lim.any())
            if self.conv_limiting:
                self.conv_lim_t = t
            ec = np.where(lim, vb_prev + (np.sign(ipred) * ilim - hc) / self.Gf, ec)
            self.ec_used = ec
            J[net.bus] += self.Gf * ec + hc
        # solve
        Vn = np.zeros(N + 1)
        Vn[:N] = lu_solve(self.lu, J[:N])
        # update branch currents and voltages
        for b in net.br:
            vb = Vn[b["pi"]] - Vn[b["ci"]]
            if b["h"] is None:
                b["i"][:] = 0; b["v"] = vb; continue
            if b["sel"] is None:
                b["i"] = b["G"] @ vb + b["h"]
            else:
                sel = b["sel"]; inew = np.zeros(len(b["conds"]))
                inew[sel] = b["Gp"] @ vb[sel] + b["h"][sel]; b["i"] = inew
            b["v"] = vb
        vl = Vn[net.hp] - Vn[net.hn]
        self.il = self.lG * vl + hl; self.vl = vl
        if self.source_on:
            vs = e - Vn[net.bus]
            self.is_ = net.Gs * vs + hs; self.vs = vs
        else:
            self.is_[:] = 0
        if self.conv_on:
            vcv = self.ec_used - Vn[net.bus]
            self.ic = self.Gf * vcv + hc; self.vc = vcv
        self.V = Vn
        self.t = t
        self.controls(vr)
        for hook in self.hooks:
            hook(self)

    # ---------- converter control (virtual synchronous machine)
    def conv_emf(self, t):
        s = self.s
        p = float(np.dot(self.V[self.net.bus], self.ic))          # instantaneous three-phase power, W
        self.pf_meas += (p - self.pf_meas) * self.dt / 0.02
        prated = s.conv_kva * 1e3
        D = prated / (s.conv_droop * W0)                            # W per rad/s
        Jm = 2 * s.conv_H * prated / W0 ** 2
        dw = (-(self.pf_meas) - D * (self.omega - self.omega_set)) / (Jm * self.omega)
        self.omega += dw * self.dt
        self.theta += self.omega * self.dt
        vbus = self.rms("vbus_conv", self.V[self.net.bus])          # per phase
        vref = V0 * self.conv_kref
        err = vref - vbus
        ramp_done = (t - getattr(self, "conv_t0", -1.0)) > 0.1
        if ramp_done and not getattr(self, "conv_limiting", False) and vbus.min() > 0.8 * V0:
            self.vint = np.clip(self.vint + err * self.dt * 20.0, -0.15 * V0, 0.15 * V0)  # anti-windup
        self.E = np.sqrt(2) * (vref + 0.5 * err + self.vint)
        ramp = min(1.0, max(0.0, (t - getattr(self, "conv_t0", -1.0)) / 0.05))
        return ramp * self.E * np.sin(self.theta + PH)

    # ---------- protection, inverter trips, PLL
    def controls(self, vr):
        s, net = self.s, self.net
        # inverter trips (IEC 61727)
        vpu = vr / V0
        cond01 = vpu < 0.5
        cond2 = ((vpu >= 0.5) & (vpu < 0.85)) | ((vpu > 1.1) & (vpu < 1.35))
        cond005 = vpu >= 1.35
        self.pv_timer = np.where(cond01 | cond2 | cond005, self.pv_timer + self.dt, 0.0)
        lim = np.where(cond01, 0.1, np.where(cond005, 0.05, 2.0))
        if self.t < 0.1:
            self.pv_timer[:] = 0.0  # initialisation period: one-cycle rms windows are filling
        trip = self.pv_on & (self.pv_timer >= lim)
        if trip.any():
            self.pv_on &= ~trip
            self.events.append((self.t, f"{int(trip.sum())} inverters trip on voltage"))
        # bus PLL
        vb = self.V[net.bus]
        if not self.conv_on:
            self.rms("vbus_conv", vb)
        va = (2 * vb[0] - vb[1] - vb[2]) / 3; vbe = (vb[1] - vb[2]) / np.sqrt(3)
        vq = -va * np.sin(self.pll_th) + vbe * np.cos(self.pll_th)
        vn = max(np.hypot(va, vbe), 1.0)
        self.pll_int += 2 * (2 * np.pi * 20) ** 2 / 2 * (vq / vn) * self.dt
        self.pll_w = W0 + 2 * 0.707 * 2 * np.pi * 20 * (vq / vn) + self.pll_int
        self.pll_th = (self.pll_th + self.pll_w * self.dt) % (2 * np.pi)
        # feeder relays
        pick, dt_ = (s.relay_grid if s.relay_group == "grid" else s.relay_island)
        for j, e in enumerate(HEADS):
            b = self.fb[e]
            iabc = b["i"][:3]
            ir = self.rms(f"irel{j}", iabc)
            pdir = self.mean(f"prel{j}", vb * iabc)
            fwd = pdir > 0
            hit = (ir > pick) & fwd
            hi = (ir > s.relay_hiset) & fwd
            if self.relay_tripped[j]:
                pass
            elif hi.any():
                self.relay_tripped[j] = True; self.relay_trip_t[j] = self.t
                self.events.append((self.t, f"F{j+1} relay high-set trip"))
            elif hit.any():
                self.relay_timer[j] += self.dt
                if self.relay_timer[j] >= dt_:
                    self.relay_tripped[j] = True; self.relay_trip_t[j] = self.t
                    self.events.append((self.t, f"F{j+1} relay trip ({s.relay_group} group, {ir.max():.0f} A)"))
            else:
                self.relay_timer[j] = 0.0
            # breaker: after the operating time, open each pole at its current zero
            if self.relay_tripped[j] and self.t >= self.relay_trip_t[j] + s.breaker_time and not b["open"].all():
                changed = False
                for cc in range(len(b["conds"])):
                    if b["open"][cc]:
                        continue
                    if cc < 3 and (abs(b["i"][cc]) < 2.0 or np.sign(b["i"][cc]) != np.sign(b.get("iprev", b["i"])[cc])):
                        b["open"][cc] = True; changed = True
                    if cc == 3 and b["open"][:3].all():
                        b["open"][cc] = True; changed = True
                if changed:
                    self.factor()
                    if b["open"].all():
                        self.events.append((self.t, f"F{j+1} breaker open"))
            b["iprev"] = b["i"].copy()

    # ---------- run with an event schedule
    def run(self, t_end, schedule=(), log_every=20, probes=None):
        sched = sorted(schedule, key=lambda x: x[0])
        k = 0
        n = 0
        while self.t < t_end - 1e-12:
            while k < len(sched) and self.t >= sched[k][0] - 1e-12:
                sched[k][1](self); self.events.append((self.t, sched[k][2])); k += 1
            self.step()
            n += 1
            if n % log_every == 0:
                self.log.append(self.sample(probes))
        return self.log

    def sample(self, probes):
        net = self.net
        vr = np.sqrt(self.ring["vhouse"]["sum"] / max(self.ring["vhouse"]["n"], 1)) if "vhouse" in self.ring else np.zeros(70)
        vf = getattr(self, "vh_fund", vr)
        row = {"t": self.t, "vbus": self.V[net.bus].tolist(), "vh_max": float(vr.max()), "vh_min": float(vr.min()),
               "vh_fmax": float(vf.max()), "vh_fmin": float(vf.min()),
               "pv_on": int(self.pv_on.sum()), "ipv_sum": float(np.abs(self.ipv).sum()),
               "omega": self.omega if self.conv_on else W0, "pll_w": self.pll_w,
               "ifeed": [float(np.sqrt(self.ring[f"irel{j}"]["sum"].max() / max(self.ring[f"irel{j}"]["n"], 1))) if f"irel{j}" in self.ring else 0.0 for j in range(3)],
               "isrc": self.is_.tolist(), "iconv": self.ic.tolist() if self.conv_on else [0, 0, 0],
               "k": self.k.tolist()}
        if probes:
            for name, f in probes.items():
                row[name] = f(self)
        return row


def snapshot(kw, year, index, mode="taogrid_l1t2"):
    """Power-flow snapshot: loads, PV actually delivered, regulator ratio and the solved voltages."""
    import tier1_study as ts
    cfg = ts.load_network(kw)
    cfg["source_line_V"] = float(V0 * np.sqrt(3))       # the operating point is solved at the EMT base voltage
    p, q, pv, dur, ph, times = ts.year_inputs(cfg, year, kw)
    sl = slice(index, index + 1)
    r, used, k = ts.simulate(cfg, p[sl], q[sl], pv[sl], ph, mode, rng=0.10)
    v = r["node_voltage"][0]
    i_edges = r["edge_current"][0]
    from powerflow import Network as PFNet
    c = PFNet(cfg)
    vh = np.array([v[c.hnode[h], ph[h]] - v[c.hnode[h], 3] for h in range(70)])
    P = p[index, np.arange(70), ph]; Q = q[index, np.arange(70), ph]
    S = P + 1j * Q
    zload = np.where(np.abs(S) > 1, np.abs(vh) ** 2 / np.conj(np.where(np.abs(S) > 1, S, 1)), 1e6)
    return {"cfg": cfg, "i_edges": i_edges, "zload": zload, "pv_used": used[0], "k": k[0], "vh": vh, "v": v, "time": str(times[index]),
            "P": P, "Q": Q, "pv_rated": np.full(70, kw * 1000 / V0)}


def resolve(snap, k_new, pv_scale=1.0):
    """Power flow at the snapshot loads with fixed PV output and a given regulator ratio (e.g. a tap step)."""
    import tier1_study as ts
    cfg = snap["cfg"]
    ph = np.array(["ABC".index(h["phase"]) for h in cfg["houses"]])
    p = np.zeros((1, 70, 3)); q = np.zeros((1, 70, 3))
    p[0, np.arange(70), ph] = snap["P"]; q[0, np.arange(70), ph] = snap["Q"]
    pv = (snap["pv_used"] * pv_scale)[None, :]
    k = np.asarray(k_new, float)[None, :]
    r = ts.run(cfg, p, q, pv, k)
    from powerflow import Network as PFNet
    c = PFNet(cfg)
    v = r["node_voltage"][0]
    vh = np.array([v[c.hnode[h], ph[h]] - v[c.hnode[h], 3] for h in range(70)])
    S = snap["P"] + 1j * snap["Q"]
    zload = np.where(np.abs(S) > 1, np.abs(vh) ** 2 / np.conj(np.where(np.abs(S) > 1, S, 1)), 1e6)
    out = dict(snap)
    out.update({"v": v, "i_edges": r["edge_current"][0], "vh": vh, "zload": zload, "k": np.asarray(k_new, float),
                "pv_used": snap["pv_used"] * pv_scale})
    return out
