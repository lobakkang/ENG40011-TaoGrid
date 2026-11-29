"""Route-3 EMT scenarios (test protocol T26, T29 and a dynamic check of T10). Results: results/<scenario>.json and
results/<scenario>.png. Usage: python scenarios.py S1 S2a S2b S3 S4 S4g S5 S6   (any subset)

S1   tap change: sunny noon, 8 kWp, revised L1t, regulator in 2.5 % steps; phase A one step up and back
S2a  regulator bypass on an internal fault at sunny noon (ratio jumps to 1), no coordination
S2b  same, with each L1 applying a local fast voltage limit (export cut at 50 %/s above 252 V)
S3   upstream 11 kV loss at the evening peak; 4-pole island breaker opens, grid-forming converter starts
S4   S3 then a phase-to-neutral fault at the end of feeder 1 with the island setting group
S4g  same fault with the grid setting group left active (shows why the second group is needed)
S5   S3 then the 11 kV supply returns 115 degrees out of phase; synchronising control and reclosure
S6   grid-connected phase-to-neutral fault at the end of feeder 1, sunny noon, 10 kWp (PV blinding)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import emt  # noqa: E402
from validate import pick_indices  # noqa: E402

OUT = HERE / __import__("os").environ.get("EMT_OUT", "results")
OUT.mkdir(exist_ok=True)
STEP = 0.025
_net_cache = {}


def stepped(k):
    return 1 + STEP * np.floor((np.asarray(k) - 1) / STEP + 1e-9)


def build(snap, settings=None, fixed_pv=False):
    key = id(snap["cfg"])
    if key not in _net_cache:
        _net_cache[key] = emt.Network(snap["cfg"], 50e-6)
    net = _net_cache[key]
    s = settings or emt.Settings()
    sim = emt.Sim(net, s, snap["zload"], (snap["pv_used"] / np.abs(snap["vh"])) if fixed_pv else None,
                  snap["pv_used"], snap["pv_rated"], snap["k"])
    sim.init_phasors(snap["v"], snap["i_edges"])
    return sim


def local_vlimit(rate=0.5, vmax=252.0, release=250.0):
    """L1 local fast voltage limit: export setpoint falls at `rate` per second while the home is above vmax."""
    state = {}

    def hook(sim):
        if "base" not in state:
            state["base"] = sim.pv_avail.copy(); state["scale"] = np.ones(70)
        v = getattr(sim, "vh_fund", None)
        if v is None:
            return
        sc = state["scale"]
        sc[:] = np.where(v > vmax, np.maximum(sc - rate * sim.dt, 0.0),
                         np.where(v < release, np.minimum(sc + 0.05 * sim.dt, 1.0), sc))
        sim.pv_avail = state["base"] * sc
    return hook


def _feeder_mask(sim):
    return np.array([h["feeder"] for h in sim.net.cfg["houses"]]) != 1


PROBES = {"vbus_rms_min": lambda s: float(np.sqrt(s.ring["vbus_conv"]["sum"] / s.ring["vbus_conv"]["n"]).min()) if "vbus_conv" in s.ring else 0.0,
          "vmin_f23": lambda s: float(s.vh_fund[_feeder_mask(s)].min()),
          "vmax_f23": lambda s: float(s.vh_fund[_feeder_mask(s)].max())}


def series(log, key, f=lambda x: x):
    return np.array([f(r[key]) for r in log])


def save(name, sim, extra, plot):
    log = sim.log
    t = series(log, "t")
    res = {"scenario": name, "events": [(round(a, 4), b) for a, b in sim.events], **extra}
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / f"{name}_trace.npz", t=t, **{f"p{i}_s{j}": np.asarray(y, dtype=float)
                                                         for i, (_, ys, _) in enumerate(plot) for j, (_, y) in enumerate(ys)})
    try:
        import matplotlib
    except ImportError:              # worker without plotting: the JSON and the trace are the results
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(plot), 1, figsize=(8, 2.1 * len(plot)), sharex=True)
    for ax, (title, ys, ylab) in zip(np.atleast_1d(axes), plot):
        for lab, y in ys:
            ax.plot(t, y, lw=0.9, label=lab)
        ax.set_ylabel(ylab); ax.set_title(title, fontsize=9, loc="left"); ax.grid(alpha=0.3)
        if len(ys) > 1:
            ax.legend(fontsize=7, loc="best")
    np.atleast_1d(axes)[-1].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=130); plt.close(fig)
    print(name, json.dumps({k: v for k, v in extra.items() if not isinstance(v, list)}, default=float), flush=True)
    for e in sim.events:
        print("   ", round(e[0], 4), e[1])


def vplots(log):
    return ("House voltage (rms fundamental), highest and lowest home",
            [("max", series(log, "vh_fmax")), ("min", series(log, "vh_fmin")),
             ("252 V", np.full(len(log), 252.0)), ("216 V", np.full(len(log), 216.0))], "V")


def bus_inst(log):
    return ("LV bus phase voltages (instantaneous)", [(p, series(log, "vbus", lambda x, i=i: x[i])) for i, p in enumerate("ABC")], "V")


def noon_snapshot(kw):
    snap = emt.snapshot(kw, 2021, pick_indices()["sunny_noon"])
    return emt.resolve(snap, stepped(snap["k"]))


def s1():
    snap = noon_snapshot(8.0)
    sim = build(snap)
    k0 = sim.k.copy()
    def up(s): s.k = s.k.copy(); s.k[0] += STEP
    def down(s): s.k = k0.copy()
    sim.run(0.85, [(0.25, up, "phase A one step up (+2.5 %)"), (0.55, down, "phase A back")], log_every=10)
    log = sim.log; t = series(log, "t"); vmx = series(log, "vh_fmax")
    pre = vmx[(t > 0.15) & (t < 0.25)].mean(); post = vmx[(t > 0.4) & (t < 0.55)].mean()
    save("S1", sim, {"k_start": k0.tolist(), "vmax_before": pre, "vmax_after_step": post, "step_V": post - pre,
                     "pv_tripped": int(70 - sim.pv_on.sum())},
         [vplots(log), bus_inst(log), ("PV current, sum of |i| (instantaneous)", [("PV", series(log, "ipv_sum"))], "A")])


def s2(coord):
    snap = noon_snapshot(8.0)
    sim = build(snap)
    if coord:
        sim.hooks.append(local_vlimit())
    def bypass(s): s.k = np.ones(3)
    sim.run(3.0, [(0.25, bypass, "regulator bypass: ratio jumps to 1")], log_every=20)
    log = sim.log; t = series(log, "t"); vmx = series(log, "vh_fmax")
    over = t[(vmx > 252.5) & (t > 0.25)]
    save("S2b" if coord else "S2a", sim, {"k_start": snap["k"].tolist(), "vmax_peak": float(vmx.max()),
                                          "time_above_252p5_s": float(len(over) * 20 * 50e-6),
                                          "last_time_above_252p5": float(over.max()) if len(over) else None,
                                          "pv_tripped": int(70 - sim.pv_on.sum())},
         [vplots(log), ("PV in service (homes)", [("on", series(log, "pv_on"))], "homes"),
          ("PV current, sum of |i|", [("PV", series(log, "ipv_sum"))], "A")])


def island_l2(period=0.2):
    """L2 in island mode: every `period` s, set the converter's per-phase voltage reference so that the highest
    and lowest home on each phase fit 217-251 V (same rule as the regulator setpoint in grid mode)."""
    state = {"next": 0.0}
    ph = None

    def hook(sim):
        nonlocal ph
        if not sim.conv_on or sim.t < state["next"] or sim.t < getattr(sim, "conv_t0", 0) + 0.2:
            return
        if sim.t < getattr(sim, "conv_lim_t", -9) + 0.3:   # freeze while the converter is current-limited
            return
        state["next"] = sim.t + period
        if ph is None:
            ph = sim.net.house_phase
        v = sim.vh_fund
        live = v > 0.5 * emt.V0                              # only homes that are still supplied
        vb = np.sqrt(sim.ring["vbus_conv"]["sum"] / sim.ring["vbus_conv"]["n"])
        for a in range(3):
            m = (ph == a) & live
            if not m.any():
                continue
            hi = 251.0 / v[m].max() * vb[a]; lo = 217.0 / v[m].min() * vb[a]
            target = np.clip(emt.VNOM, lo, hi) if hi >= lo else lo
            sim.conv_kref[a] = np.clip(target / emt.V0, 0.9, 1.1)
    return hook


def island_setup(group="island"):
    snap = emt.snapshot(8.0, 2021, pick_indices()["evening_peak"])
    sim = build(snap, emt.Settings(relay_group="grid"))
    def loss(s):
        s.source_on = False; s.factor()
    def detect(s):
        s.pv_on[:] = False                    # L1 transfer trip (no PV at this hour anyway)
        s.s.relay_group = group
    def start(s):
        s.conv_on = True; s.conv_t0 = s.t; s.theta = 0.0; s.omega = emt.W0; s.factor()
    sim.hooks.append(island_l2())
    return sim, [(0.2, loss, "11 kV supply lost (upstream breaker opens)"),
                 (0.25, detect, f"loss detected: island breaker opens, relays to {group} group"),
                 (0.30, start, "grid-forming converter starts (soft start 50 ms)")]


def conv_plots(log):
    return [("Converter current (instantaneous)", [(p, series(log, "iconv", lambda x, i=i: x[i])) for i, p in enumerate("ABC")], "A"),
            ("Island frequency", [("converter", series(log, "omega") / (2 * np.pi))], "Hz")]


def s3():
    sim, ev = island_setup()
    sim.run(1.5, ev, log_every=20, probes=PROBES)
    log = sim.log; t = series(log, "t"); vmn = series(log, "vh_fmin"); vmx = series(log, "vh_fmax")
    vbus_rms = series(log, "vbus_rms_min")
    back = t[(t > 0.3) & (vbus_rms > 0.9 * emt.V0)]
    settled = (t > 1.2)
    save("S3", sim, {"interruption_s": float(back.min() - 0.2) if len(back) else None,
                     "vmin_settled": float(vmn[settled].min()), "vmax_settled": float(vmx[settled].max()),
                     "vmax_transient": float(vmx[t > 0.3].max()),
                     "f_settled_Hz": float(series(log, "omega")[settled].mean() / (2 * np.pi)),
                     "load_kW": float(sim.pf_meas / 1e3)},
         [vplots(log), bus_inst(log)] + conv_plots(log))


def s4(group):
    sim, ev = island_setup(group)
    def fault(s):
        s.faults.append((25, 0, 0.01)); s.factor()
    sim.run(2.2, ev + [(1.0, fault, "phase-A-to-neutral fault (0.01 ohm) at the end of feeder 1")], log_every=20, probes=PROBES)
    log = sim.log; t = series(log, "t")
    trip = [e for e in sim.events if "relay" in e[1] and "trip" in e[1]]
    save("S4" if group == "island" else "S4g", sim,
         {"relay_group": group, "trip_time_after_fault_s": (trip[0][0] - 1.0) if trip else None,
          "healthy_feeders_tripped": int(sum("F2" in e[1] or "F3" in e[1] for e in trip)),
          "conv_peak_A": float(np.abs(np.array([r["iconv"] for r in log])).max()),
          "vmax_during_fault_all_homes": float(series(log, "vh_fmax")[(t > 1.0) & (t < (trip[0][0] + 0.06 if trip else 2.2))].max()),
          "vmax_transient_after_clear": float(series(log, "vh_fmax")[(t > (trip[0][0] + 0.06 if trip else 2.2))].max()) if trip else None,
          "vmin_healthy_feeders_after_clear": float(series(log, "vmin_f23")[t > (trip[0][0] + 0.3 if trip else 2.1)].min()) if trip else None,
          "vmax_healthy_feeders_after_clear": float(series(log, "vmax_f23")[t > (trip[0][0] + 0.3 if trip else 2.1)].max()) if trip else None},
         [vplots(log), ("Feeder-head current (rms, worst phase)", [(f"F{j+1}", series(log, "ifeed", lambda x, j=j: x[j])) for j in range(3)], "A")] + conv_plots(log))


def s5():
    sim, ev = island_setup()
    state = {"avail": False, "ok_for": 0.0, "closed_at": None, "off": False}
    gphase = np.deg2rad(115.0)
    def back(s):
        s.grid_phase = gphase; state["avail"] = True
    def sync(s):
        if not state["avail"] or state["closed_at"] is not None:
            if state["closed_at"] is not None and not state["off"] and s.t > state["closed_at"] + 0.2:
                s.conv_on = False; s.factor(); state["off"] = True
                s.events.append((s.t, "converter returns to standby")); s.s.relay_group = "grid"
            return
        vb = s.dft("vbusA", s.V[s.net.bus[0]], s.t)
        dth = (gphase - np.angle(vb) + np.pi) % (2 * np.pi) - np.pi
        df = (s.omega - emt.W0) / (2 * np.pi)
        dv = abs(abs(vb) - emt.V0 * s.k[0]) / emt.V0
        D = s.s.conv_kva * 1e3 / (s.s.conv_droop * emt.W0)
        s.omega_set = emt.W0 + s.pf_meas / D + np.clip(2.0 * dth, -2 * np.pi * 0.5, 2 * np.pi * 0.5)
        state["dth"] = dth
        if abs(dth) < np.deg2rad(10) and abs(df) < 0.1 and dv < 0.05:
            state["ok_for"] += s.dt
        else:
            state["ok_for"] = 0.0
        if state["ok_for"] >= 0.1:
            s.source_on = True; s.factor(); state["closed_at"] = s.t
            s.events.append((s.t, f"synchronism check passed: 4-pole breaker closes (dtheta {np.rad2deg(dth):.1f} deg, df {df:.3f} Hz)"))
    sim.hooks.append(sync)
    sim.run(6.0, ev + [(1.0, back, "11 kV supply returns, 115 degrees out of phase")], log_every=20,
            probes={"dtheta_deg": lambda s: float(np.rad2deg(state.get("dth", 0.0)))})
    log = sim.log; t = series(log, "t")
    ca = state["closed_at"]
    isrc = np.abs(np.array([r["isrc"] for r in log]))
    save("S5", sim, {"time_to_reclose_s": (ca - 1.0) if ca else None,
                     "source_current_peak_after_close_A": float(isrc[(t > (ca or 9)) & (t < (ca or 9) + 0.1)].max()) if ca else None,
                     "vh_range_after_close": [float(series(log, "vh_fmin")[t > (ca or 9) + 0.5].min()), float(series(log, "vh_fmax")[t > (ca or 9) + 0.5].max())] if ca else None},
         [vplots(log), ("Phase difference grid - island", [("dtheta", series(log, "dtheta_deg"))], "deg"),
          ("Island frequency", [("converter", series(log, "omega") / (2 * np.pi))], "Hz"),
          ("Transformer-side current (instantaneous)", [(p, series(log, "isrc", lambda x, i=i: x[i])) for i, p in enumerate("ABC")], "A")])


def s6():
    snap = noon_snapshot(10.0)
    sim = build(snap, emt.Settings(relay_group="grid"))
    def fault(s):
        s.faults.append((25, 0, 0.01)); s.factor()
    probes = {"vinst_max": lambda s: float(np.abs(s.V[s.net.hp] - s.V[s.net.hn]).max())}
    sim.run(3.2, [(0.3, fault, "phase-A-to-neutral fault (0.01 ohm) at the end of feeder 1")], log_every=20, probes=probes)
    log = sim.log; t = series(log, "t")
    trip = [e for e in sim.events if "relay" in e[1] and "trip" in e[1]]
    f1 = series(log, "ifeed", lambda x: x[0])
    t_open = next((e[0] for e in sim.events if e[1] == "F1 breaker open"), None)
    post = t > (t_open if t_open is not None else t[-1])
    last_pv = max((e[0] for e in sim.events if "inverters trip" in e[1] and t_open is not None and e[0] > t_open), default=None)
    save("S6", sim, {"trip_time_after_fault_s": (trip[0][0] - 0.3) if trip else None,
                     "healthy_feeders_tripped": int(sum("F2" in e[1] or "F3" in e[1] for e in trip)),
                     "F1_current_first_100ms_A": float(f1[(t > 0.32) & (t < 0.4)].mean()),
                     "pv_tripped": int(70 - sim.pv_on.sum()),
                     "breaker_open_s": t_open,
                     "vinst_peak_after_open_V": float(series(log, "vinst_max")[post].max()) if post.any() else None,
                     "vrms_peak_after_open_V": float(series(log, "vh_fmax")[post].max()) if post.any() else None,
                     "last_inverter_trip_after_open_s": (last_pv - t_open) if last_pv is not None else None,
                     "inverter_bridge_limit_reached": bool(sim.pv_clamped)},
         [vplots(log), ("Highest instantaneous home voltage", [("max |v|", series(log, "vinst_max"))], "V"),
          ("Feeder-head current (rms, worst phase)", [(f"F{j+1}", series(log, "ifeed", lambda x, j=j: x[j])) for j in range(3)], "A"),
          ("PV in service (homes)", [("on", series(log, "pv_on"))], "homes")])


if __name__ == "__main__":
    fns = {"S1": s1, "S2a": lambda: s2(False), "S2b": lambda: s2(True), "S3": s3, "S4": lambda: s4("island"),
           "S4g": lambda: s4("grid"), "S5": s5, "S6": s6}
    for name in sys.argv[1:]:
        t0 = time.time(); fns[name](); print(f"   ({time.time() - t0:.0f} s)", flush=True)
