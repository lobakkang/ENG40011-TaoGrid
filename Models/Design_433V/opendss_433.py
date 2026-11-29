"""OpenDSS cross-check (T49) repeated on the 433 V networks, plus snapshots under TaoGrid control.

The element-by-element OpenDSS build of Models/Validation_OpenDSS/opendss_crosscheck.py is reused unchanged except the
source: 433 V line instead of 415 V (network files B1_433.json and B2_433.json). Cases:
  the 19 snapshots of T49 (highest PV, evening peak, mid-morning at 4, 8, 16 kWp, regulator ratio 0.95 on B1 8 kWp)
  controlled snapshots: the TaoGrid controller (lite.control, every home reporting voltage, sensitivities from the plant,
  section estimate, predictive restore) at the highest-PV step of 2025, Package B on B1 16 kWp and B2 16 kWp, Package A
  on B2 16 kWp with power factor 0.90, all homes with PV and a random half. The delivered PV, the reactive power of the
  inverters and the regulator ratio found by the controller are given to OpenDSS. The OpenDSS build has one source ratio
  for the three phases, so a case whose controller set different ratios per phase is recorded and not compared.
Output: results/opendss433/crosscheck.json and crosscheck_worst.json
Usage: python opendss_433.py  (desktop, needs OpenDSS 11 registered, a few minutes)
"""
import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite  # noqa: E402
from lite import ts, ex, feeder_groups  # noqa: E402

SRC = (HERE.parent / "Validation_OpenDSS" / "opendss_crosscheck.py").read_text(encoding="utf-8")
for a, b in (("0.415", "0.433"), ('"B1.json"', '"B1_433.json"'), ('"B2.json"', '"B2_433.json"'),
             ('OUT = HERE / "results"', 'OUT = Path(r"%s")' % (HERE / "results" / "opendss433"))):
    assert a in SRC, a
    SRC = SRC.replace(a, b)
SRC = SRC.replace('HERE = Path(__file__).resolve().parent', 'HERE = Path(r"%s")' % (HERE.parent / "Validation_OpenDSS"))
od = types.ModuleType("od433")
od.__file__ = str(HERE / "opendss_433.py")
exec(compile(SRC.replace('if __name__ == "__main__":\n    main()', ""), "od433", "exec"), od.__dict__)


def compare(dss, cfg, p, q_eff, pv_act, k, r, c, ph):
    od.build(dss, cfg, float(k))
    res = od.solve(dss, cfg, p, q_eff, pv_act)
    if res is None:
        return None
    V, I, loss, p_src, algo, its = res
    vt = r["node_voltage"][0]; hn = c.hnode
    u_ts = np.abs(vt[hn, ph] - vt[hn, 3]); u_od = np.abs(V[hn, ph] - V[hn, 3])
    return {"dv_max_V": float(np.max(np.abs(u_od - u_ts))), "v_max_V": float(u_ts.max()), "v_min_V": float(u_ts.min()),
            "loss_W_taogrid": float(r["loss_W"][0]), "loss_W_opendss": float(loss), "opendss_algorithm": algo}


def main():
    od.main()                                                   # the 19 T49 snapshots at 433 V
    import win32com.client as w
    dss = w.Dispatch("OpenDSSEngine.DSS"); dss.Start(0)
    rows = []
    for net, pkg, kw, adopt in (("B1", "B", 16, 1.0), ("B1", "B", 16, 0.5), ("B2", "B", 16, 1.0), ("B2", "A", 16, 1.0), ("B2", "A", 16, 0.5)):
        ts.NETWORK = od.NETS[net]
        ex.STATE["tan"] = float(np.tan(np.arccos(0.9))) if pkg == "A" else 0.0
        cfg = ts.load_network(kw)
        p, q, pv, dur, ph, tiso = ts.year_inputs(cfg, 2025, kw)
        ex.STATE["ph"] = ph
        if adopt < 1:
            has = np.zeros(70, bool); has[np.random.default_rng(1).choice(70, 35, replace=False)] = True
            pv = pv * has[None, :]
        feeder, heads, grp = feeder_groups(cfg, ph)
        S = lite.sensitivity(cfg, p, q, pv, ph)
        t = int(np.argmax(pv.sum(axis=1)))
        r, used, k = lite.control(cfg, p[t:t + 1], q[t:t + 1], pv[t:t + 1], ph, grp=grp, feeder=feeder, heads=heads,
                                  metered=np.arange(70), report=False, rng=0.10 if pkg == "B" else 0.0, margin=0.0, S=S,
                                  rho=0.0, headexact=True, guard="pred")
        q_eff = q[t].copy()
        q_eff[np.arange(70), ph] += used[0] * ex.STATE["tan"]
        r1 = ex._run(cfg, p[t:t + 1], q_eff[None], used, k)
        c = od.Network(cfg)
        k0 = k[0]
        row = {"network": net, "package": pkg, "kWp": kw, "adopt": adopt, "time": str(tiso[t]), "ratio": k0.tolist(),
               "pv_kW": float(used.sum() / 1e3)}
        if np.ptp(k0) >= 1e-12:      # the OpenDSS build has one source ratio for the three phases
            row["note"] = "regulator ratio differs by phase, not compared (the T49 snapshots cover the ratio 0.95 case)"
        else:
            row.update(compare(dss, cfg, p[t], q_eff, used[0], k0[0], r1, c, ph) or {"opendss_converged": False})
        rows.append(row)
        print(json.dumps(rows[-1]), flush=True)
    (od.OUT / "crosscheck_controlled.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
