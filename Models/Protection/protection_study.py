"""Route-3 protection study on the Existing System benchmark network (Models/Tier1_Validation/benchmark).

Short-circuit currents follow the IEC 60909 approach with the benchmark's four-conductor impedances:
  maximum: voltage factor c = 1.05, cable resistance at 20 C, strong 11 kV source (20 kA, JKR design level)
  minimum: c = 0.95, cable resistance at 90 C (benchmark values), weak 11 kV source (100 MVA)
  Phase-to-neutral loop impedance along the path: sum of (Zaa - Zan - Zna + Znn) for the faulted phase.
  Dyn transformer: phase-to-neutral loop through the transformer taken as Z1 (Z0 = Z1, benchmark assumption).
  Three-phase: positive-sequence impedance Z1 = Zself - mean(Zmutual) per section.
  Series regulator (LVRSys 580 A class): uk about 0.3 % on 400 kVA, added at the LV bus.

Checks
  1  feeder-head device: 125 A gG fuse (largest gG that meets In <= 0.906 Iz for 35 mm2 Cu, Iz = 147.4 A) or a
     moulded-case breaker with electronic trip; minimum fault at the feeder end must reach the 5 s operating
     current (IEC 60364-4-41 distribution circuits)
  2  house cut-out: 63 A gG; minimum fault at the house terminals through the 8 m service
  3  protection blinding: PV inverters on the faulted feeder phase inject 1.2 x rated current; the share that
     flows back towards the source reduces the current seen by the feeder-head device
  4  sympathetic operation: the same PV injection on a healthy feeder flows back through its head device
  5  island (Tier 3): the grid-forming converter is current-limited; required per-phase fault current
  6  adiabatic withstand of the main and service cables
gG gates: 5 s operating current and 10 s non-operating current interpolated log-log between the IEC 60269 gates
for 25, 80 and 250 A published by Mersen (TM-104); confirm against IEC 60269-1 Table 3 before final use.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "Tier1_Validation"
sys.path.insert(0, str(T1 / "benchmark" / "steady" / "python"))
from powerflow import Network  # noqa: E402

U0 = float(__import__("os").environ.get("PROT_U0", "240.0"))   # phase-to-neutral voltage: 240 V nominal (IEC 60909), PROT_U0=250 for the 433 V no-load check
ALPHA_CU = 0.00393
R20_FACTOR = 1 / (1 + ALPHA_CU * 70)   # 90 C -> 20 C
GATES = {25: (52, 110), 80: (215, 425), 250: (750, 1650)}  # In: (Imin 10 s, Imax 5 s), IEC 60269 via Mersen TM-104


def gate(In):
    xs = np.log(sorted(GATES)); i10 = np.log([GATES[k][0] for k in sorted(GATES)]); i5 = np.log([GATES[k][1] for k in sorted(GATES)])
    x = np.log(In)
    return float(np.exp(np.interp(x, xs, i10))), float(np.exp(np.interp(x, xs, i5)))


def mv_impedance(sk_mva, c=1.1, xr=10.0):
    z = c * 433.0 ** 2 / (sk_mva * 1e6)
    r = z / np.sqrt(1 + xr ** 2)
    return complex(r, r * xr)


def main():
    # PROT_NETWORK / PROT_TAG (2026-11-08): run on another baseline, e.g. Models/Baselines/networks/B2.json and _B2
    net = __import__("os").environ.get("PROT_NETWORK") or str(T1 / "benchmark/steady/config/network_1ph.json")
    cfg = json.loads(Path(net).read_text(encoding="utf-8"))
    c = Network(cfg)
    Z = c.Z.copy()                       # (E, 4, 4) at 90 C
    kinds = c.kinds
    cable = np.isin(kinds, ["main", "service"])
    phase = np.array(["ABC".index(h["phase"]) for h in cfg["houses"]])
    feeder = np.array([h["feeder"] for h in cfg["houses"]])
    hnode = c.hnode
    tap = np.array([h["tap"] for h in cfg["houses"]])
    z_reg = complex(0, 0.003 * 0.4 ** 2 / 0.4e6 * (0.433 / 0.4) ** 2)  # uk 0.3 % on 400 kVA, LV referred

    def path(node):
        e = []
        while node > 0:
            k = c.incoming[node]; e.append(k); node = c.parent[k]
        return e[::-1]

    def loop_pn(edges, a, temp):
        s = 0j
        for e in edges:
            z = Z[e].copy()
            if temp == 20 and cable[e]:
                z = z.real * R20_FACTOR + 1j * z.imag
            if kinds[e] == "transformer":
                s += z[a, a]          # Z1 of the Dyn transformer
            else:
                s += z[a, a] - z[a, 3] - z[3, a] + z[3, 3]
        return s

    def z1(edges, temp):
        s = 0j
        for e in edges:
            z = Z[e].copy()
            if temp == 20 and cable[e]:
                z = z.real * R20_FACTOR + 1j * z.imag
            if kinds[e] == "transformer":
                s += z[0, 0]
            else:
                off = np.mean([z[0, 1], z[0, 2], z[1, 2]])
                s += np.mean(np.diag(z)[:3]) - off
        return s

    zmv_max, zmv_min = mv_impedance(381.0), mv_impedance(100.0)
    res = {"assumptions": {"U0_V": U0, "c_max": 1.05, "c_min": 0.95, "mv_max_MVA": 381.0, "mv_min_MVA": 100.0,
                           "z_regulator_ohm": abs(z_reg)}}
    # 1. feeder nodes
    fe = {}
    first = {1: 1, 2: 25, 3: 48}
    for f in (1, 2, 3):
        homes = np.flatnonzero(feeder == f)
        end_tap = tap[homes].max()
        rows = []
        for tp in sorted(set(tap[homes])):
            ed = path(tp)
            a_list = phase[homes[tap[homes] == tp]]
            zmax3 = zmv_max + z_reg + z1(ed, 20)
            ik3 = 1.05 * U0 / abs(zmax3)
            ik1min = min(0.95 * U0 / abs(zmv_min + z_reg + loop_pn(ed, a, 90)) for a in range(3))
            rows.append({"node": int(tp), "distance_m": 20 * (int(tp) - first[f]), "ik3_max_A": ik3, "ik1_min_A": ik1min})
        fe[f] = rows
    res["feeder_nodes"] = fe
    # 2. house terminals (through the service)
    house = []
    for h in range(70):
        ed = path(hnode[h]); a = phase[h]
        ik1 = 0.95 * U0 / abs(zmv_min + z_reg + loop_pn(ed, a, 90))
        ik1max = 1.05 * U0 / abs(zmv_max + z_reg + loop_pn(ed, a, 20))
        house.append({"home": h + 1, "feeder": int(feeder[h]), "phase": "ABC"[a], "ik1_min_A": ik1, "ik1_max_A": ik1max})
    res["houses"] = house

    g125, g63 = gate(125), gate(63)
    res["gates"] = {"gG125": {"I10s_no_op": g125[0], "I5s_op": g125[1]}, "gG63": {"I10s_no_op": g63[0], "I5s_op": g63[1]}}
    ends = {f: fe[f][-1] for f in fe}
    res["check_feeder_head"] = {f"F{f}": {"end_ik1_min_A": ends[f]["ik1_min_A"], "gG125_5s_ok": ends[f]["ik1_min_A"] >= g125[1],
                                          "margin": ends[f]["ik1_min_A"] / g125[1]} for f in ends}
    hmin = min(house, key=lambda x: x["ik1_min_A"])
    res["check_cutout"] = {"min_house": hmin, "gG63_5s_ok": hmin["ik1_min_A"] >= g63[1], "margin": hmin["ik1_min_A"] / g63[1]}

    # 3./4. blinding and sympathetic operation for PV sizes
    blind = {}
    for kw in (4, 8, 10):
        i_pv = 1.2 * kw * 1000 / U0
        out = {}
        for f in (1, 2, 3):
            homes = np.flatnonzero(feeder == f)
            end_node = int(tap[homes].max())
            ed_end = path(end_node)
            for a in range(3):
                hs = homes[phase[homes] == a]
                zf = zmv_min + z_reg + loop_pn(ed_end, a, 90)
                i_src = 0.95 * U0 / abs(zf)
                back = 0.0
                for h in hs:
                    ed_j = path(int(tap[h]))
                    zsj = abs(zmv_min + z_reg + loop_pn(ed_j, a, 90))
                    zjf = max(abs(zf) - zsj, 0.0)
                    back += i_pv * zjf / (zsj + zjf)
                out[f"F{f}{'ABC'[a]}"] = {"homes": int(len(hs)), "source_fault_A": i_src, "pv_backflow_A": back,
                                          "head_device_sees_A": i_src - back, "reduction_pct": 100 * back / i_src,
                                          "still_clears_gG125_5s": (i_src - back) >= g125[1],
                                          "sympathetic_backfeed_A": len(hs) * i_pv,
                                          "sympathetic_below_gG125_10s_gate": len(hs) * i_pv < g125[0]}
        blind[f"{kw}kWp"] = out
    res["pv_effects"] = blind

    # 5. island: converter current needed
    worst_end = min(e["ik1_min_A"] for e in ends.values())
    res["island"] = {"needed_with_gG125_A": g125[1], "note": "converter must supply this per phase for 5 s",
                     "converter_kVA_for_2pu": g125[1] / 2 * 3 * U0 / 1e3, "converter_kVA_for_3pu": g125[1] / 3 * 3 * U0 / 1e3}
    # 6. adiabatic withstand (k = 143 for Cu/XLPE): I^2 t <= k^2 S^2; worst case current just reaching the 5 s gate
    res["adiabatic"] = {"main_35mm2_k2S2": (143 * 35) ** 2, "main_I2t_at_5s_gate": g125[1] ** 2 * 5,
                        "service_25mm2_k2S2": (143 * 25) ** 2, "service_I2t_at_5s_gate": g63[1] ** 2 * 5}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"protection_study{__import__('os').environ.get('PROT_TAG', '')}.json").write_text(json.dumps(res, indent=1, default=float))

    print("gG 125 A: 10 s non-op %.0f A, 5 s op %.0f A | gG 63 A: %.0f / %.0f A" % (g125[0], g125[1], g63[0], g63[1]))
    for f in fe:
        print(f"F{f}: bus Ik3max {fe[f][0]['ik3_max_A']/1e3:.1f} kA, end ({fe[f][-1]['distance_m']} m) Ik1min {fe[f][-1]['ik1_min_A']:.0f} A "
              f"-> 125 A gG 5 s margin x{fe[f][-1]['ik1_min_A']/g125[1]:.2f}")
    print("bus Ik3max with strong MV: %.1f kA (regulator Icw 15 kA / 1 s)" % (fe[1][0]["ik3_max_A"] / 1e3))
    print("weakest house terminal Ik1min %.0f A (home H%02d) -> 63 A gG margin x%.2f" % (hmin["ik1_min_A"], hmin["home"], hmin["ik1_min_A"] / g63[1]))
    for kw, o in blind.items():
        worst = max(o.values(), key=lambda x: x["reduction_pct"])
        sym = max(x["sympathetic_backfeed_A"] for x in o.values())
        print(f"{kw}: worst blinding {worst['reduction_pct']:.1f} % (device sees {worst['head_device_sees_A']:.0f} A, clears 5 s: "
              f"{worst['still_clears_gG125_5s']}) | max backfeed into healthy feeder {sym:.0f} A vs 10 s gate {g125[0]:.0f} A")
    print("island: converter must give %.0f A per phase for 5 s -> %.0f kVA at 2 pu, %.0f kVA at 3 pu" %
          (g125[1], res["island"]["converter_kVA_for_2pu"], res["island"]["converter_kVA_for_3pu"]))
    print("adiabatic main: I2t %.2e <= k2S2 %.2e ; service: %.2e <= %.2e" % (res["adiabatic"]["main_I2t_at_5s_gate"],
          res["adiabatic"]["main_35mm2_k2S2"], res["adiabatic"]["service_I2t_at_5s_gate"], res["adiabatic"]["service_25mm2_k2S2"]))


if __name__ == "__main__":
    main()
