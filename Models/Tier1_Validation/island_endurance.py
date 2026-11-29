"""Tier 3 backup supply: how long the island carries the community after a loss of the 11 kV supply, 2021-2025.

Energy-balance screening on the frozen benchmark inputs (the EMT model, Models/EMT S3-S5, shows that the island
forms, holds 216-252 V and resynchronises. This study answers how long it can last).

Island assets
  station converter  150 kVA grid-forming (EMT model), power limit 150 kW at unity power factor
  station battery    E kWh, swept 0-933 kWh, one-way efficiency sqrt(0.90)
  PV                 the homes' available PV (4 or 8 kWp each). In the island L2 sets export limits so that PV
                     covers the load and charges the battery up to the converter limit, the rest is curtailed
  load               70 homes, benchmark 15-minute series, plus 3 % network losses
Reserve policy at the start of an outage
  backup reserve     the battery is held full for backup (100 % state of charge)
  shared             the battery also serves daily cycling, so on average half of it is available (50 %)
Outage start         every 15-minute step of 2021-2025 (175,296 starts per case)
Durations            1, 2, 4, 8, 12, 24 and 48 h
Result               share of starts in which every home is supplied for the whole duration, and the share when
                     the island sheds to an essential load of 30 % of the home load (assumption: refrigeration,
                     lighting, fans and communication)

Output: results/island_endurance.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ETA = np.sqrt(0.90)
P_CONV = 150.0
LOSS = 1.03
SIZES = [0, 117, 233, 466, 699, 933]
HOURS = [1, 2, 4, 8, 12, 24, 48]


def series(kw):
    L, P = [], []
    for y in range(2021, 2026):
        d = np.load(HERE / "inputs" / f"hybrid_{y}_15min.npz")
        L.append(d["load_household_W"].sum(axis=1) / 1e3 * LOSS)
        P.append(d["SB4_NS_ac_unit_W"] / 1e3 * (kw / 4) * 70)
    return np.concatenate(L), np.concatenate(P)


def served(load, pv, E, soc0, steps):
    """Vectorised over all start times: True where no load is lost within `steps` 15-minute intervals."""
    n = len(load) - steps
    e = np.full(n, E * soc0)
    ok = np.ones(n, bool)
    for k in range(steps):
        net = load[k:k + n] - pv[k:k + n]                     # kW, >0 needs storage
        dis = np.clip(net, 0, None)
        ch = np.clip(-net, 0, P_CONV)
        need = dis * 0.25 / ETA                                 # kWh drawn from the battery
        ok &= (dis <= P_CONV + 1e-9) & (need <= e + 1e-9)
        e = np.minimum(E, np.maximum(e - need, 0) + ch * 0.25 * ETA)
    return float(ok.mean())


def main():
    out = {"assumptions": {"converter_kW": P_CONV, "loss_factor": LOSS, "eta_round_trip": 0.90, "essential_share": 0.30}}
    for kw in (4, 8):
        load, pv = series(kw)
        out[f"{kw}kWp"] = {"community_peak_kW": float(load.max())}
        for E in SIZES:
            for policy, soc0 in (("reserve", 1.0), ("shared", 0.5)):
                for frac, tag in ((1.0, "all"), (0.3, "essential")):
                    key = f"E{E}_{policy}_{tag}"
                    out[f"{kw}kWp"][key] = {h: served(load * frac, pv, E, soc0, h * 4) for h in HOURS}
                    print(kw, key, {h: round(v * 100, 1) for h, v in out[f"{kw}kWp"][key].items()}, flush=True)
    (HERE / "results" / "island_endurance.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
