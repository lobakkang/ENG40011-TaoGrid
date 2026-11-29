"""Independent cross-check of the TaoGrid four-wire power flow against EPRI OpenDSS 11 (T49).

Both baselines (B1 weak feeders, B2 strong feeders) are rebuilt element by element in OpenDSS from the same network
JSON: an ideal 415 V source with its neutral earthed, the transformer as a series phase impedance, every 20 m main
section as a four-conductor line with the full 4 x 4 R and X matrices, and every 8 m service as a two-conductor
(phase + neutral) line. The neutral is earthed only at the source, as in the TaoGrid solver. Homes are single-phase
constant-power loads and PV generators connected phase to neutral.

For each snapshot the TaoGrid solver runs first (no control, or a fixed regulator ratio k), and OpenDSS then solves the
same loads, reactive powers and delivered PV. Compared: every home's phase-to-neutral voltage on its own phase, the
neutral voltage at each home, phase and neutral currents in every main section, transformer power and losses.

Snapshots (2025 inputs): highest PV, highest evening load and a mid-morning point, at 4, 8 and 16 kWp per home on
each baseline, plus a regulated case (ratio 0.95) on B1.
Output: results/crosscheck.json, results/crosscheck_summary.md, results/crosscheck_voltages.png
Usage: python opendss_crosscheck.py   (needs the numba environment and pywin32 with OpenDSS 11 registered)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "Tier1_Validation"
sys.path.insert(0, str(T1)); sys.path.insert(0, str(T1 / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402
from powerflow import Network  # noqa: E402

NETS = {"B1": HERE.parent / "Baselines" / "networks" / "B1.json", "B2": HERE.parent / "Baselines" / "networks" / "B2.json"}
OUT = HERE / "results"
VPH = 0.415 / np.sqrt(3)


def mat(m):
    """OpenDSS lower-triangular matrix string."""
    m = np.asarray(m)
    return "(" + " | ".join(" ".join(f"{m[i, j]:.12g}" for j in range(i + 1)) for i in range(len(m))) + ")"


def build(dss, cfg, k=1.0):
    t = dss.Text
    t.Command = "Clear"
    t.Command = (f"New Circuit.xc basekv=0.415 pu={k:.10f} phases=3 bus1=n0.1.2.3 MVAsc3=1e9 MVAsc1=1e9 baseMVA=100")
    for e_id, e in enumerate(cfg["edges"]):
        R = np.asarray(e["R_ohm"], float); X = np.asarray(e["X_ohm"], float)
        p, c = e["parent"], e["child"]
        if e["kind"] == "transformer":
            R = R.copy(); X = X.copy(); R[3, 3] = 1e-9          # neutral path of zero impedance in the solver
            bus1 = f"n{p}.1.2.3.0"                              # source neutral is earth
            t.Command = (f"New Line.e{e_id} phases=4 bus1={bus1} bus2=n{c}.1.2.3.4 length=1 units=none "
                         f"rmatrix={mat(R)} xmatrix={mat(X)} cmatrix={mat(np.zeros((4, 4)))}")
        elif e["kind"] == "main":
            t.Command = (f"New Line.e{e_id} phases=4 bus1=n{p}.1.2.3.4 bus2=n{c}.1.2.3.4 length=1 units=none "
                         f"rmatrix={mat(R)} xmatrix={mat(X)} cmatrix={mat(np.zeros((4, 4)))}")
        else:                                                   # service: its phase and the neutral only
            h = next(x for x in cfg["houses"] if x["node"] == c)
            ph = "ABC".index(h["phase"]); idx = [ph, 3]
            R2, X2 = R[np.ix_(idx, idx)], X[np.ix_(idx, idx)]
            t.Command = (f"New Line.e{e_id} phases=2 bus1=n{p}.{ph + 1}.4 bus2=n{c}.{ph + 1}.4 length=1 units=none "
                         f"rmatrix={mat(R2)} xmatrix={mat(X2)} cmatrix={mat(np.zeros((2, 2)))}")
    for i, h in enumerate(cfg["houses"]):
        ph = "ABC".index(h["phase"]) + 1
        t.Command = (f"New Load.L{i} phases=1 conn=wye bus1=n{h['node']}.{ph}.4 kV={VPH:.6f} kW=0 kvar=0 model=1 "
                     "vminpu=0.05 vmaxpu=3")
        t.Command = (f"New Generator.G{i} phases=1 conn=wye bus1=n{h['node']}.{ph}.4 kV={VPH:.6f} kW=0 kvar=0 model=1 "
                     "vminpu=0.05 vmaxpu=3")
    t.Command = "Set voltagebases=[0.415]"
    t.Command = "Calcvoltagebases"
    t.Command = "Set mode=snapshot maxiterations=500 tolerance=1e-12"


def solve(dss, cfg, P, Q, PV):
    t = dss.Text; ck = dss.ActiveCircuit
    for i, h in enumerate(cfg["houses"]):
        ph = "ABC".index(h["phase"])
        t.Command = f"Edit Load.L{i} kW={P[i, ph] / 1e3:.12g} kvar={Q[i, ph] / 1e3:.12g}"
        t.Command = f"Edit Generator.G{i} kW={max(PV[i], 1e-9) / 1e3:.12g} kvar=0"
    t.Command = "Set algorithm=normal"
    t.Command = "Solve"
    algo = "normal"
    if not ck.Solution.Converged:                              # heavy reverse flow: ramp the PV from the last solution
        algo = "normal, PV ramped in 20 steps"
        t.Command = "Set maxiterations=5000"
        for f in np.linspace(0.05, 1.0, 20):
            for i, h in enumerate(cfg["houses"]):
                t.Command = f"Edit Generator.G{i} kW={max(PV[i] * f, 1e-9) / 1e3:.12g}"
            t.Command = "Solve"
            if not ck.Solution.Converged:
                break
        t.Command = "Set maxiterations=500"
    if not ck.Solution.Converged:
        return None
    nn = len(cfg["edges"]) + 1
    V = np.zeros((nn, 4), complex)
    for n in range(nn):
        ck.SetActiveBus(f"n{n}")
        b = ck.ActiveBus
        v = np.asarray(b.Voltages).reshape(-1, 2); v = v[:, 0] + 1j * v[:, 1]
        for node, val in zip(b.Nodes, v):
            if 1 <= node <= 4:
                V[n, node - 1] = val
    I = np.zeros((len(cfg["edges"]), 4), complex)
    for e_id, e in enumerate(cfg["edges"]):
        if e["kind"] == "service":
            continue
        ck.SetActiveElement(f"Line.e{e_id}")
        c = np.asarray(ck.ActiveCktElement.Currents).reshape(-1, 2); c = c[:, 0] + 1j * c[:, 1]
        I[e_id] = c[:4]                                         # terminal 1, conductors 1-4
    loss = ck.Losses[0]                                        # W, includes the source equivalent (negligible)
    p_src = -ck.TotalPower[0] * 1e3                            # kW delivered by the source, sign to import positive
    return V, I, loss, p_src, algo, ck.Solution.Iterations


def snapshots(pv_profile, load_total):
    t_pv = int(np.argmax(pv_profile))
    hours = np.arange(len(load_total)) % 96
    eve = np.where((hours >= 72) & (hours < 92))[0]            # 18:00-23:00
    t_eve = int(eve[np.argmax(load_total[eve])])
    day = t_pv - t_pv % 96
    t_mid = day + 38                                           # 09:30 on the day of the highest PV
    return {"highest PV": t_pv, "evening peak": t_eve, "mid-morning": t_mid}


def main():
    import win32com.client as w
    dss = w.Dispatch("OpenDSSEngine.DSS"); dss.Start(0)
    OUT.mkdir(exist_ok=True)
    rows, pairs = [], []
    for net, path in NETS.items():
        ts.NETWORK = path
        for kw in (4, 8, 16):
            cfg = ts.load_network(kw)
            p, q, pv, dur, ph, tiso = ts.year_inputs(cfg, 2025, kw)
            c = Network(cfg)
            snaps = snapshots(pv[:, 0], p.sum(axis=(1, 2)))
            cases = [(name, t, 1.0) for name, t in snaps.items()]
            if net == "B1" and kw == 8:
                cases.append(("highest PV, regulator ratio 0.95", snaps["highest PV"], 0.95))
            for name, t, k in cases:
                r = ts.run(cfg, p[t:t + 1], q[t:t + 1], pv[t:t + 1], k=None if k == 1.0 else np.array([k]))
                pv_act = r["pv_actual_W"][0]
                build(dss, cfg, k)
                res = solve(dss, cfg, p[t], q[t], pv_act)
                if res is None:
                    rows.append({"network": net, "kWp": kw, "case": name, "time": str(tiso[t]), "ratio": k,
                                 "opendss_converged": False, "pv_kW": float(pv_act.sum() / 1e3),
                                 "v_max_V": float(np.abs(r["house_voltage_RMS"][0][np.arange(70), ph]).max())})
                    print("OpenDSS did not converge", net, kw, name, rows[-1], flush=True)
                    continue
                V, I, loss, p_src, algo, its = res
                vt = r["node_voltage"][0]; it = r["edge_current"][0]
                hn = c.hnode
                u_ts = np.abs(vt[hn, ph] - vt[hn, 3]); u_od = np.abs(V[hn, ph] - V[hn, 3])
                n_ts = np.abs(vt[hn, 3]); n_od = np.abs(V[hn, 3])
                mains = [e for e, x in enumerate(cfg["edges"]) if x["kind"] in ("main", "transformer")]
                i_ts = np.abs(it[mains]); i_od = np.abs(I[mains])
                big = i_ts > 1.0
                rel = np.abs(i_od - i_ts)[big] / i_ts[big]
                g_ts = float(r["grid_W"][0] - c.config["transformer"]["P0_W"])   # solver adds core loss to grid power
                row = {"network": net, "kWp": kw, "case": name, "time": str(tiso[t]), "ratio": k, "opendss_algorithm": algo,
                       "opendss_iterations": int(its), "taogrid_iterations": int(r["iterations"][0]),
                       "pv_kW": float(pv_act.sum() / 1e3), "load_kW": float(p[t].sum() / 1e3),
                       "v_min_V": float(u_ts.min()), "v_max_V": float(u_ts.max()),
                       "dv_max_V": float(np.max(np.abs(u_od - u_ts))), "dv_mean_V": float(np.mean(np.abs(u_od - u_ts))),
                       "dvn_max_V": float(np.max(np.abs(n_od - n_ts))),
                       "di_max_rel": float(rel.max()) if rel.size else 0.0, "di_max_A": float(np.max(np.abs(i_od - i_ts))),
                       "i_max_A": float(i_ts.max()),
                       "grid_kW_taogrid": g_ts / 1e3, "grid_kW_opendss": p_src / 1e3,
                       "loss_W_taogrid": float(r["loss_W"][0]), "loss_W_opendss": float(loss)}
                rows.append(row)
                pairs.append((net, kw, u_ts.tolist(), u_od.tolist()))
                print(json.dumps({x: (float(f"{v:.4g}") if isinstance(v, float) else v) for x, v in row.items()}), flush=True)
                print("   sample home voltages TaoGrid", np.round(u_ts[:3], 6), "OpenDSS", np.round(u_od[:3], 6), flush=True)
    (OUT / "crosscheck.json").write_text(json.dumps({"rows": rows, "pairs": pairs}, indent=1), encoding="utf-8")
    ok = [r for r in rows if r.get("opendss_converged", True)]
    worst = {"cases": len(rows), "converged": len(ok), "dv_max_V": max(r["dv_max_V"] for r in ok), "dvn_max_V": max(r["dvn_max_V"] for r in ok),
             "di_max_rel": max(r["di_max_rel"] for r in ok),
             "dgrid_max_kW": max(abs(r["grid_kW_taogrid"] - r["grid_kW_opendss"]) for r in ok),
             "dloss_max_rel": max(abs(r["loss_W_opendss"] - r["loss_W_taogrid"]) / max(r["loss_W_taogrid"], 1) for r in ok)}
    print("WORST", json.dumps(worst))
    (OUT / "crosscheck_worst.json").write_text(json.dumps(worst, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
