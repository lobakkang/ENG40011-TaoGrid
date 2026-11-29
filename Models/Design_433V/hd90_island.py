"""Tier 3 island on the final product, B2 Tier 1 at 433 V (T34/T13 and T44 restated, 28 November 2026).

Endurance (T34/T13): Tier1_Validation/island_endurance.py unchanged (energy balance of the 70 homes' 2021-2025 loads
plus 3 % losses against their PV and the 150 kVA / E kWh station unit, every 15-minute start, outage 1-48 h). The
balance uses only the loads, the PV and the unit, not the network or the controller (in the island L2 sets export
limits so that PV covers the load and charges the unit up to the converter limit), so it applies to the final design
as it stands. Run here at 4, 8, 12 and 16 kWp (the final product's sizes) instead of 4 and 8.

Island fault clearing (T44): Baselines/protection_baselines.py's island check (the method of Protection_Design_Route3.md
section 5) recomputed on the final network, B2 at 433 V: converter limit at 433 V and the 250 V no-load phase voltage
(the earlier figure, 313 A, was at 415 V). It depends on the network and the protection settings, not on the
controller.

Writes results/hd90/island_final_B2B.json.  Usage: python hd90_island.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M / "Tier1_Validation"))
import island_endurance as ie  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, str(M / "Tier1_Validation" / "benchmark" / "steady" / "python"))
from powerflow import Network  # noqa: E402


def island_fault(net="B2_433", u0=433.0 / np.sqrt(3), v_line=433.0):
    """Baselines/protection_baselines.py's island check on the final network: the feeder-end fault current is the
    smaller of the grid-forming converter's short-time limit (1.5 pu of 150 kVA, at 433 V: 300 A) and 0.95 x the
    no-load phase voltage (250 V) over the cable loop impedance from the station bus; the island relay group (pickup
    120 A) needs 1.5 x 120 = 180 A."""
    cfg = json.loads((M / "Baselines" / "networks" / f"{net}.json").read_text(encoding="utf-8"))
    c = Network(cfg)
    conv = 1.5 * 150e3 / (np.sqrt(3) * v_line)
    res = {"network": net, "U0_V": round(u0, 1), "converter_limit_A": round(conv, 1), "island_pickup_A": 120.0, "needed_A": 180.0, "feeders": {}}
    for f in (1, 2, 3):
        mains = [k for k, e in enumerate(cfg["edges"]) if e["kind"] == "main" and e.get("feeder") == f]
        node = c.child[mains[-1]]
        zloop = 0.0
        for ph_ in range(3):
            n, zl = node, 0j
            while n > 0:
                e = c.incoming[n]; zz = c.Z[e]
                if c.kinds[e] != "transformer":
                    zl += zz[ph_, ph_] - zz[ph_, 3] - zz[3, ph_] + zz[3, 3]
                n = c.parent[e]
            zloop = max(zloop, abs(zl))
        i_isl = min(conv, 0.95 * u0 / zloop)
        res["feeders"][f] = {"end_loop_ohm": round(zloop, 4), "island_fault_A": round(i_isl, 1),
                             "converter_limited": bool(conv < 0.95 * u0 / zloop), "margin_vs_needed": round(i_isl / 180.0, 2),
                             "island_ok": bool(i_isl >= 180.0)}
    return res


def main():
    out = {"note": __doc__.split("\n\n")[0].replace("\n", " "),
           "assumptions": {"converter_kW": ie.P_CONV, "loss_factor": ie.LOSS, "eta_round_trip": 0.90, "essential_share": 0.30},
           "endurance": {}}
    for kw in (4, 8, 12, 16):
        load, pv = ie.series(kw)
        r = {"community_peak_kW": float(load.max())}
        for E in ie.SIZES:
            for policy, soc0 in (("reserve", 1.0), ("shared", 0.5)):
                for frac, tag in ((1.0, "all"), (0.3, "essential")):
                    r[f"E{E}_{policy}_{tag}"] = {h: ie.served(load * frac, pv, E, soc0, h * 4) for h in ie.HOURS}
        out["endurance"][f"{kw}kWp"] = r
        print(kw, "E233 reserve all", {h: round(v * 100, 1) for h, v in r["E233_reserve_all"].items()}, flush=True)
    out["island_fault"] = island_fault()
    (HERE / "results" / "hd90").mkdir(parents=True, exist_ok=True)
    (HERE / "results" / "hd90" / "island_final_B2B.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
