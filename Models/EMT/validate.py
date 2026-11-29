"""V0: the EMT model in steady state must reproduce the frozen power flow at the same operating point.

2021, 8 kWp per home, revised L1t: the sunny midday interval with the largest PV output and a light-load evening
interval. Loads are set to the impedances that draw the power-flow powers at the power-flow voltages, PV
inverters to the power-flow currents (fixed), the regulator to the power-flow ratios. After 0.3 s the one-cycle
rms voltage of every home is compared with the power-flow magnitude.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import emt  # noqa: E402


def pick_indices():
    d = np.load(emt.T1 / "inputs" / "hybrid_2021_15min.npz")
    pv = d["SB4_NS_ac_unit_W"]; load = d["load_household_W"].sum(axis=1)
    noon = int(np.argmax(pv))
    t = d["time_iso"].astype(str); hr = np.array([int(s[11:13]) for s in t])
    eve = int(np.flatnonzero((hr >= 19) & (hr <= 21))[np.argmax(load[(hr >= 19) & (hr <= 21)])])
    return {"sunny_noon": noon, "evening_peak": eve}


def main():
    out = {}
    for name, idx in pick_indices().items():
        snap = emt.snapshot(8.0, 2021, idx)
        net = emt.Network(snap["cfg"], 50e-6)
        ipv = snap["pv_used"] / np.abs(snap["vh"])
        sim = emt.Sim(net, emt.Settings(), snap["zload"], ipv, snap["pv_used"], snap["pv_rated"], snap["k"])
        sim.init_phasors(snap["v"], snap["i_edges"])
        t0 = time.time()
        sim.run(0.3, log_every=200)
        vr = np.sqrt(sim.ring["vhouse"]["sum"] / sim.ring["vhouse"]["n"])
        ref = np.abs(snap["vh"])
        err = vr - ref
        out[name] = {"time": snap["time"], "k": snap["k"].tolist(), "pv_kW": float(snap["pv_used"].sum() / 1e3),
                     "max_abs_error_V": float(np.abs(err).max()), "mean_abs_error_V": float(np.abs(err).mean()),
                     "pf_vmax": float(ref.max()), "emt_vmax": float(vr.max()), "pf_vmin": float(ref.min()), "emt_vmin": float(vr.min()),
                     "runtime_s": round(time.time() - t0, 1)}
        print(name, json.dumps(out[name]), flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "validation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
