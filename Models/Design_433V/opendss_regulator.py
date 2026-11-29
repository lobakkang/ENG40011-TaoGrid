"""OpenDSS cross-check of the Tier 1 regulator with a different ratio on each phase (review r16, 28 November 2026).

opendss_433.py compares only snapshots whose regulator ratio is the same on the three phases, because the OpenDSS
build (Validation_OpenDSS/opendss_crosscheck.py at 433 V) has one source ratio. Here that build is used unchanged
except the source: the circuit's own source is moved to an unconnected bus, and three ideal single-phase sources
(MVAsc 1e9, as the original) feed phases A, B and C of the LV bus at 250 V x ratio of that phase, at 0, -120 and +120
degrees, which is how the project's solver applies the series regulator (source EMF times the per-phase ratio).
Network B2 at 433 V (B2_433.json), 2025, Tier 1:
  controlled   the final controller (lite.control with the learn_s2 table and learned feeder-phase map) at the step of
               highest PV, 16 kWp, every home and a random half (draw 1): its delivered PV and its per-phase ratios
  forced       ratios 0.95 / 0.975 / 1.0 (A / B / C) and 1.025 / 1.0 / 0.975, at that noon step with the controller's PV
               output (every home), and at the evening peak of 2025 without PV
Compared as in T49: home voltage (phase to neutral) and neutral voltage at every home, phase and neutral current in
every main section and the transformer, losses.
Output: results/opendss433/crosscheck_regulator.json.  Usage (desktop, needs OpenDSS registered): python opendss_regulator.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opendss_433 as o4  # noqa: E402  (builds the 433 V OpenDSS module o4.od)
from lite import ts, ex, feeder_groups  # noqa: E402
import lite  # noqa: E402
import learn_s2  # noqa: E402

od = o4.od


def build_ratio(dss, cfg, k3):
    od.build(dss, cfg, 1.0)
    t = dss.Text
    t.Command = "Edit Vsource.source bus1=srcdummy.1.2.3"
    vph = 0.433 / np.sqrt(3)
    for a, ang in zip(range(3), (0.0, -120.0, 120.0)):
        t.Command = (f"New Vsource.reg{'ABC'[a]} phases=1 bus1=n0.{a + 1} basekv={vph:.9f} pu={k3[a]:.10f} angle={ang} "
                     "MVAsc1=1e9 MVAsc3=1e9")
    t.Command = "Calcvoltagebases"


def compare(dss, cfg, p, q, pv, k3, ph):
    r = ex._run(cfg, p[None], q[None], pv[None], np.asarray(k3, float)[None])
    build_ratio(dss, cfg, k3)
    res = od.solve(dss, cfg, p, q, pv)
    if res is None:
        return {"opendss_converged": False}
    V, I, loss, p_src, algo, its = res
    c = od.Network(cfg)
    vt = r["node_voltage"][0]; it = r["edge_current"][0]
    hn = c.hnode
    u_ts = np.abs(vt[hn, ph] - vt[hn, 3]); u_od = np.abs(V[hn, ph] - V[hn, 3])
    n_ts = np.abs(vt[hn, 3]); n_od = np.abs(V[hn, 3])
    mains = [e for e, x in enumerate(cfg["edges"]) if x["kind"] in ("main", "transformer")]
    i_ts = np.abs(it[mains]); i_od = np.abs(I[mains])
    big = i_ts > 1.0
    rel = np.abs(i_od - i_ts)[big] / i_ts[big]
    bus = vt[c.child[0]]; bus_od = V[1]
    return {"ratio": [float(x) for x in k3], "opendss_algorithm": algo, "opendss_iterations": int(its),
            "pv_kW": float(pv.sum() / 1e3), "load_kW": float(p.sum() / 1e3),
            "bus_V_taogrid": [round(float(abs(bus[a] - bus[3])), 3) for a in range(3)],
            "bus_V_opendss": [round(float(abs(bus_od[a] - bus_od[3])), 3) for a in range(3)],
            "v_min_V": float(u_ts.min()), "v_max_V": float(u_ts.max()),
            "dv_max_V": float(np.max(np.abs(u_od - u_ts))), "dv_mean_V": float(np.mean(np.abs(u_od - u_ts))),
            "dvn_max_V": float(np.max(np.abs(n_od - n_ts))),
            "di_max_rel": float(rel.max()) if rel.size else 0.0, "di_max_A": float(np.max(np.abs(i_od - i_ts))), "i_max_A": float(i_ts.max()),
            "loss_W_taogrid": float(r["loss_W"][0]), "loss_W_opendss": float(loss)}


def main():
    import win32com.client as w
    dss = w.Dispatch("OpenDSSEngine.DSS"); dss.Start(0)
    ts.NETWORK = od.NETS["B2"]
    ex.STATE["tan"] = 0.0
    rows = []
    for adopt in (1.0, 0.5):
        cfg = ts.load_network(16.0)
        p, q, pv, dur, ph, tiso = ts.year_inputs(cfg, 2025, 16.0)
        ex.STATE["ph"] = ph
        if adopt < 1:
            has = np.zeros(70, bool); has[np.random.default_rng(1).choice(70, 35, replace=False)] = True
            pv = pv * has[None, :]
        _, heads, grp = feeder_groups(cfg, ph)
        S, g, rec = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93, seed=1 if adopt < 1 else 0, variant="all")
        t = int(np.argmax(pv.sum(axis=1)))
        r, used, k = lite.control(cfg, p[t:t + 1], q[t:t + 1], pv[t:t + 1], ph, grp=g, feeder=g // 3, heads=heads,
                                  metered=np.arange(70), report=False, rng=0.10, margin=0.0, S=S, rho=0.0, headexact=True, guard="pred")
        row = {"case": "controlled, highest PV", "adopt": adopt, "time": str(tiso[t]), "learn_map_accuracy": rec["map_accuracy"],
               **compare(dss, cfg, p[t], q[t], used[0], k[0], ph)}
        rows.append(row); print(json.dumps(row), flush=True)
        if adopt == 1.0:
            hours = np.arange(len(p)) % 96
            eve = np.flatnonzero((hours >= 72) & (hours < 92))
            te = int(eve[np.argmax(p[eve].sum(axis=(1, 2)))])
            for k3 in ((0.95, 0.975, 1.0), (1.025, 1.0, 0.975)):
                row = {"case": "forced ratios, highest PV, controller's PV", "adopt": adopt, "time": str(tiso[t]),
                       **compare(dss, cfg, p[t], q[t], used[0], k3, ph)}
                rows.append(row); print(json.dumps(row), flush=True)
                row = {"case": "forced ratios, evening peak, no PV", "adopt": adopt, "time": str(tiso[te]),
                       **compare(dss, cfg, p[te], q[te], np.zeros(70), k3, ph)}
                rows.append(row); print(json.dumps(row), flush=True)
    out = {"note": __doc__.split("\n\n")[0].replace("\n", " "),
           "summary": {"dv_max_V": max(r.get("dv_max_V", 0) for r in rows), "di_max_rel": max(r.get("di_max_rel", 0) for r in rows),
                       "all_converged": all(r.get("opendss_converged", True) for r in rows)}, "rows": rows}
    (od.OUT / "crosscheck_regulator.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
